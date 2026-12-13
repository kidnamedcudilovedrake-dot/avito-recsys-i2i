import time
import numpy as np
import polars as pl
from scipy import sparse

from candidates_v3 import US_HOUR, US_DAY, SES30_GAP_US, _top_k_from_csr
from candidates_v4 import build_active_catalog_at_tcut


def compute_rp3_bm25(
    requests_df: pl.DataFrame,
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    causal_offline_gap_hours: int = 6,
    use_historical_catalog: bool = False,
    alpha: float = 0.85,
    beta: float = 0.35,
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
) -> pl.DataFrame:
    """
    Leak-free RP3beta (user-graph i2i & u2i + 30-min session-graph i2i) and Okapi BM25 (i2i & u2i).
    Runs across 100% of active items (including the entire long tail that EASE top-2000 cannot cover!).
    Returns DataFrame with:
      ['request_id', 'item_id', 'score_rp3_i2i', 'score_rp3_u2i', 'score_rp3_ses', 'score_bm25_i2i', 'score_bm25_u2i'].
    """
    t0 = time.time()
    t_off = t_cut - causal_offline_gap_hours * US_HOUR
    active_cat = build_active_catalog_at_tcut(t_cut, catalog, history_path, use_historical_catalog)

    if "microcat_id" not in requests_df.columns:
        requests_df = requests_df.join(
            active_cat.rename({"item_id": "anchor_item_id"}),
            on="anchor_item_id",
            how="left",
        )

    req_users = requests_df.select("user_id").unique()
    req_mr = requests_df.select(["microcat_id", "region_id"]).unique()
    hist_scan = pl.scan_parquet(history_path)

    cat_active = (
        active_cat.lazy()
        .join(req_mr.lazy(), on=["microcat_id", "region_id"], how="inner")
        .select(["item_id", "microcat_id", "region_id"])
    )

    off_hist = (
        hist_scan.filter((pl.col("event_time_offset_us") >= t_off - 28 * US_DAY) & (pl.col("event_time_offset_us") < t_off))
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(cat_active, on="item_id", how="inner")
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message").then(pl.lit(2, dtype=pl.Int8))
            .when(pl.col("event_type") == "favorite").then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("etype")
        )
        .drop("event_type")
        .collect()
    )

    user_hist = (
        hist_scan.filter(pl.col("event_time_offset_us") <= t_cut)
        .join(req_users.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(active_cat.lazy().select(["item_id", "microcat_id", "region_id"]), on="item_id", how="inner")
        .collect()
    )

    user_msgs_all = (
        user_hist.filter(pl.col("event_type") == "first_text_message")
        .select(["user_id", "item_id"]).unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("was_msg"))
    )

    user_seeds = (
        requests_df.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", "microcat_id", "region_id"])
        .join(user_hist.select(["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "region_id"]), on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter((pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us")) & (pl.col("item_id") != pl.col("anchor_item_id")))
        .group_by(["request_id", "microcat_id", "region_id", "anchor_view_offset_us", "item_id"])
        .agg([
            pl.col("event_time_offset_us").max().alias("last_t"),
            pl.when(pl.col("event_type") == "first_text_message").then(3.0)
            .when(pl.col("event_type") == "favorite").then(2.2)
            .otherwise(1.0).max().alias("ev_w"),
        ])
        .with_columns(
            (pl.col("ev_w") * (-((pl.col("anchor_view_offset_us") - pl.col("last_t")).cast(pl.Float64) / (4.0 * US_DAY))).exp()).cast(pl.Float32).alias("seed_w")
        )
        .sort(["request_id", "seed_w"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(20)
        .select(["request_id", "microcat_id", "region_id", "item_id", "seed_w"])
    )

    off_parts = off_hist.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    req_parts = requests_df.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    seed_parts = user_seeds.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)

    rp3_i_r, rp3_i_i, rp3_i_s = [], [], []
    rp3_u_r, rp3_u_i, rp3_u_s = [], [], []
    rp3_s_r, rp3_s_i, rp3_s_s = [], [], []
    bm_i_r, bm_i_i, bm_i_s = [], [], []
    bm_u_r, bm_u_i, bm_u_s = [], [], []

    for key, r_df in req_parts.items():
        if key not in off_parts:
            continue
        h_df = off_parts[key]
        if h_df.height < 10:
            continue

        item_arr = h_df["item_id"].to_numpy()
        user_arr = h_df["user_id"].to_numpy()
        time_arr = h_df["event_time_offset_us"].to_numpy()
        etype_arr = h_df["etype"].to_numpy()

        uniq_items, item_idx = np.unique(item_arr, return_inverse=True)
        uniq_users, user_idx = np.unique(user_arr, return_inverse=True)
        n_items, n_users = len(uniq_items), len(uniq_users)
        if n_items < 5 or n_users < 5:
            continue

        age_days = (t_off - time_arr).astype(np.float32) / float(US_DAY)
        t_decay = np.exp(-age_days / 12.0).astype(np.float32)
        ev_w = np.where(etype_arr == 2, 5.0, np.where(etype_arr == 1, 2.5, 1.0)).astype(np.float32)
        w_raw = (t_decay * ev_w).astype(np.float32)

        # User-Item matrix X: (n_items, n_users)
        X = sparse.csr_matrix((w_raw, (item_idx, user_idx)), shape=(n_items, n_users), dtype=np.float32)
        X.sum_duplicates()

        # 1. RP3beta on user graph
        item_deg = np.asarray(X.sum(axis=1)).ravel() + 1e-8
        user_deg = np.asarray(X.sum(axis=0)).ravel() + 1e-8
        P_iu = sparse.diags((1.0 / item_deg).astype(np.float32)) @ X
        P_ui = (X @ sparse.diags((1.0 / user_deg).astype(np.float32))).T.tocsr()
        pop_pen = np.power(item_deg + 1.0, -beta).astype(np.float32)

        # 2. RP3beta on 30-min session graph
        order = np.lexsort((time_arr, user_idx))
        u_s, t_s, i_s = user_idx[order], time_arr[order], item_idx[order]
        w_s = w_raw[order]
        new_ses = np.empty(len(u_s), dtype=np.bool_)
        new_ses[0] = True
        new_ses[1:] = (u_s[1:] != u_s[:-1]) | ((t_s[1:] - t_s[:-1]) > SES30_GAP_US)
        ses_idx = np.cumsum(new_ses, dtype=np.int32) - 1
        n_ses = int(ses_idx[-1]) + 1
        S = sparse.csr_matrix((w_s, (i_s, ses_idx)), shape=(n_items, n_ses), dtype=np.float32)
        S.sum_duplicates()
        s_ideg = np.asarray(S.sum(axis=1)).ravel() + 1e-8
        s_sdeg = np.asarray(S.sum(axis=0)).ravel() + 1e-8
        P_is = sparse.diags((1.0 / s_ideg).astype(np.float32)) @ S
        P_si = (S @ sparse.diags((1.0 / s_sdeg).astype(np.float32))).T.tocsr()
        s_pop_pen = np.power(s_ideg + 1.0, -beta).astype(np.float32)

        # 3. Okapi BM25
        X_bm = X.copy()
        u_df = np.bincount(X_bm.indices, minlength=n_users).astype(np.float32)
        idf_u = np.log((n_items - u_df + 0.5) / (u_df + 0.5) + 1.0).astype(np.float32)
        dl_i = np.asarray(X_bm.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(np.mean(dl_i)) + 1e-8
        row_len_factor = bm25_k1 * (1.0 - bm25_b + bm25_b * (dl_i / avgdl))
        rows_rep = np.repeat(np.arange(n_items, dtype=np.int32), np.diff(X_bm.indptr))
        tf = X_bm.data
        X_bm.data = (idf_u[X_bm.indices] * tf * (bm25_k1 + 1.0) / (tf + row_len_factor[rows_rep] + 1e-8)).astype(np.float32)
        bm_norm = np.power(np.asarray(X_bm.power(2).sum(axis=1)).ravel() + 1e-8, 0.4) + 0.5
        X_bm_n = sparse.diags((1.0 / bm_norm).astype(np.float32)) @ X_bm
        bm_diag = np.asarray(X_bm_n.power(2).sum(axis=1)).ravel().astype(np.float32)

        req_id_arr = r_df["request_id"].to_numpy()
        anchor_arr = r_df["anchor_item_id"].to_numpy()
        rid_to_anc = dict(zip(req_id_arr, anchor_arr))
        uniq_anc, inv_anc = np.unique(anchor_arr, return_inverse=True)

        pos = np.searchsorted(uniq_items, uniq_anc)
        vmask = (pos < n_items) & (uniq_items[np.minimum(pos, n_items - 1)] == uniq_anc)
        v_loc, v_orig = pos[vmask], np.where(vmask)[0]

        if len(v_loc) > 0:
            CHUNK = 4096
            a_rp3, a_rp3s, a_bm = {}, {}, {}
            for c0 in range(0, len(v_loc), CHUNK):
                cl = v_loc[c0:c0 + CHUNK]
                co = v_orig[c0:c0 + CHUNK]

                sim_r = P_iu[cl] @ P_ui
                sim_r.data = np.power(np.maximum(sim_r.data, 0.0), alpha).astype(np.float32)
                sim_r = sim_r @ sparse.diags(pop_pen)
                rr, cc, vv = _top_k_from_csr(sim_r, 50)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != cl[r_i]:
                        a_rp3.setdefault(co[r_i], []).append((uniq_items[c_i], v_i))

                sim_rs = P_is[cl] @ P_si
                sim_rs.data = np.power(np.maximum(sim_rs.data, 0.0), alpha).astype(np.float32)
                sim_rs = sim_rs @ sparse.diags(s_pop_pen)
                rr, cc, vv = _top_k_from_csr(sim_rs, 45)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != cl[r_i]:
                        a_rp3s.setdefault(co[r_i], []).append((uniq_items[c_i], v_i))

                sim_b = X_bm_n[cl] @ X_bm_n.T
                rr, cc, vv = _top_k_from_csr(sim_b, 50)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != cl[r_i]:
                        a_bm.setdefault(co[r_i], []).append((uniq_items[c_i], v_i))

            for rp, oa in enumerate(inv_anc):
                rid = req_id_arr[rp]
                if oa in a_rp3:
                    ps = a_rp3[oa]
                    rp3_i_r.extend([rid] * len(ps))
                    rp3_i_i.extend([p[0] for p in ps])
                    rp3_i_s.extend([p[1] for p in ps])
                if oa in a_rp3s:
                    ps = a_rp3s[oa]
                    rp3_s_r.extend([rid] * len(ps))
                    rp3_s_i.extend([p[0] for p in ps])
                    rp3_s_s.extend([p[1] for p in ps])
                if oa in a_bm:
                    ps = a_bm[oa]
                    bm_i_r.extend([rid] * len(ps))
                    bm_i_i.extend([p[0] for p in ps])
                    bm_i_s.extend([p[1] for p in ps])

        if key in seed_parts:
            sd = seed_parts[key]
            s_rids, s_items, s_ws = sd["request_id"].to_numpy(), sd["item_id"].to_numpy(), sd["seed_w"].to_numpy()
            sp = np.searchsorted(uniq_items, s_items)
            sv = (sp < n_items) & (uniq_items[np.minimum(sp, n_items - 1)] == s_items)
            if np.any(sv):
                uniq_sr, sr_inv = np.unique(s_rids[sv], return_inverse=True)
                Q = sparse.csr_matrix((s_ws[sv], (sr_inv, sp[sv])), shape=(len(uniq_sr), n_items), dtype=np.float32)
                Q = sparse.diags((1.0 / (np.asarray(Q.sum(axis=1)).ravel() + 1e-8)).astype(np.float32)) @ Q
                sr_anc = np.array([rid_to_anc[r] for r in uniq_sr], dtype=np.int32)

                CHUNK = 4096
                for c0 in range(0, len(uniq_sr), CHUNK):
                    Qs = Q[c0:c0 + CHUNK]
                    sim_ru = (Qs @ P_iu) @ P_ui
                    sim_ru.data = np.power(np.maximum(sim_ru.data, 0.0), alpha).astype(np.float32)
                    sim_ru = sim_ru @ sparse.diags(pop_pen)
                    rr, cc, vv = _top_k_from_csr(sim_ru, 65)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cit = uniq_items[c_i]
                        if cit != sr_anc[c0 + r_i]:
                            rp3_u_r.append(uniq_sr[c0 + r_i])
                            rp3_u_i.append(cit)
                            rp3_u_s.append(v_i)

                    sim_bu = (Qs @ X_bm_n) @ X_bm_n.T - Qs.multiply(bm_diag)
                    rr, cc, vv = _top_k_from_csr(sim_bu, 60)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cit = uniq_items[c_i]
                        if cit != sr_anc[c0 + r_i]:
                            bm_u_r.append(uniq_sr[c0 + r_i])
                            bm_u_i.append(cit)
                            bm_u_s.append(v_i)

    rb_cols = ["score_rp3_i2i", "score_rp3_u2i", "score_rp3_ses", "score_bm25_i2i", "score_bm25_u2i"]
    dfs = []
    for col, (rl, il, sl) in [
        ("score_rp3_i2i", (rp3_i_r, rp3_i_i, rp3_i_s)),
        ("score_rp3_u2i", (rp3_u_r, rp3_u_i, rp3_u_s)),
        ("score_rp3_ses", (rp3_s_r, rp3_s_i, rp3_s_s)),
        ("score_bm25_i2i", (bm_i_r, bm_i_i, bm_i_s)),
        ("score_bm25_u2i", (bm_u_r, bm_u_i, bm_u_s)),
    ]:
        if il:
            d = pl.DataFrame({"request_id": rl, "item_id": np.array(il, dtype=np.int32), col: np.array(sl, dtype=np.float32)})
            missing = [pl.lit(0.0, dtype=pl.Float32).alias(c) for c in rb_cols if c != col]
            dfs.append(d.with_columns(missing).select(["request_id", "item_id"] + rb_cols))

    if not dfs:
        return pl.DataFrame({"request_id": pl.Series([], dtype=pl.String), "item_id": pl.Series([], dtype=pl.Int32), **{c: pl.Series([], dtype=pl.Float32) for c in rb_cols}})

    rb_df = (
        pl.concat(dfs, how="vertical")
        .group_by(["request_id", "item_id"])
        .agg([pl.col(c).max() for c in rb_cols])
        .join(requests_df.select(["request_id", "user_id", "anchor_item_id"]), on="request_id", how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("was_msg").is_null())
        .drop(["user_id", "anchor_item_id", "was_msg"])
    )
    print(f"  RP3beta+BM25 done: {rb_df.height:,} pairs in {time.time()-t0:.1f}s", flush=True)
    return rb_df


def merge_v5_with_rp3_bm25(cands_v5: pl.DataFrame, rb_df: pl.DataFrame, max_candidates: int = 200) -> pl.DataFrame:
    v5_cols = [c for c in cands_v5.columns if c not in ("request_id", "item_id")]
    rb_cols = ["score_rp3_i2i", "score_rp3_u2i", "score_rp3_ses", "score_bm25_i2i", "score_bm25_u2i"]

    m = cands_v5.join(rb_df, on=["request_id", "item_id"], how="full", coalesce=True)
    fill_exprs = [pl.col(c).fill_null(9999 if c.startswith("rk_") else 0.0) for c in v5_cols]
    fill_exprs += [pl.col(c).fill_null(0.0) for c in rb_cols]
    m = m.with_columns(fill_exprs)

    m = m.with_columns([
        pl.when(pl.col(c) > 0)
        .then(pl.col(c).rank("ordinal", descending=True).over("request_id"))
        .otherwise(pl.lit(9999, dtype=pl.UInt32))
        .alias(f"rk_{c[6:]}")
        for c in rb_cols
    ])

    m = m.with_columns(
        (
            pl.col("stage1_rrf")
            + pl.when(pl.col("score_rp3_u2i") > 0).then(pl.lit(3.0, dtype=pl.Float32) / (pl.col("rk_rp3_u2i").cast(pl.Float32) + 8.0)).otherwise(0.0)
            + pl.when(pl.col("score_rp3_i2i") > 0).then(pl.lit(2.4, dtype=pl.Float32) / (pl.col("rk_rp3_i2i").cast(pl.Float32) + 8.0)).otherwise(0.0)
            + pl.when(pl.col("score_rp3_ses") > 0).then(pl.lit(1.8, dtype=pl.Float32) / (pl.col("rk_rp3_ses").cast(pl.Float32) + 8.0)).otherwise(0.0)
            + pl.when(pl.col("score_bm25_u2i") > 0).then(pl.lit(2.0, dtype=pl.Float32) / (pl.col("rk_bm25_u2i").cast(pl.Float32) + 8.0)).otherwise(0.0)
            + pl.when(pl.col("score_bm25_i2i") > 0).then(pl.lit(1.6, dtype=pl.Float32) / (pl.col("rk_bm25_i2i").cast(pl.Float32) + 8.0)).otherwise(0.0)
        ).alias("stage1_rrf")
    )

    return (
        m.sort(["request_id", "stage1_rrf"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(max_candidates)
    )


def add_rp3_bm25_derived(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_rp3_u2i")).alias("sl_x_rp3_u2i"),
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_rp3_i2i")).alias("sl_x_rp3_i2i"),
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_bm25_u2i")).alias("sl_x_bm25_u2i"),
        (pl.col("score_rp3_u2i") / (pl.col("score_rp3_u2i").max().over("request_id") + 1e-6)).alias("rp3_u2i_rel_max"),
        (pl.col("score_rp3_i2i") / (pl.col("score_rp3_i2i").max().over("request_id") + 1e-6)).alias("rp3_i2i_rel_max"),
        (pl.col("score_rp3_ses") / (pl.col("score_rp3_ses").max().over("request_id") + 1e-6)).alias("rp3_ses_rel_max"),
        (pl.col("score_bm25_u2i") / (pl.col("score_bm25_u2i").max().over("request_id") + 1e-6)).alias("bm25_u2i_rel_max"),
        (pl.col("score_bm25_i2i") / (pl.col("score_bm25_i2i").max().over("request_id") + 1e-6)).alias("bm25_i2i_rel_max"),
        ((pl.col("score_rp3_u2i") - pl.col("score_rp3_u2i").mean().over("request_id")) / (pl.col("score_rp3_u2i").std().over("request_id") + 1e-6)).alias("z_rp3_u2i"),
        ((pl.col("score_rp3_i2i") - pl.col("score_rp3_i2i").mean().over("request_id")) / (pl.col("score_rp3_i2i").std().over("request_id") + 1e-6)).alias("z_rp3_i2i"),
        ((pl.col("score_bm25_u2i") - pl.col("score_bm25_u2i").mean().over("request_id")) / (pl.col("score_bm25_u2i").std().over("request_id") + 1e-6)).alias("z_bm25_u2i"),
    ])
