import time
import numpy as np
import polars as pl
from scipy import sparse

from candidates_v3 import US_HOUR, US_DAY, _top_k_from_csr
from candidates_v4 import build_active_catalog_at_tcut


def compute_ease_and_markov(
    requests_df: pl.DataFrame,
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    causal_offline_gap_hours: int = 6,
    use_historical_catalog: bool = False,
    ease_max_items: int = 2000,
    ease_reg: float = 250.0,
) -> pl.DataFrame:
    """
    Leak-free EASE (i2i + u2i) & Directed Chronological Markov (item_t -> item_{t+1,2} within 15 min).
    Offline history strictly < t_cut - 6h; user seeds strictly <= anchor_view_offset_us;
    contacted items excluded across full history <= t_cut.
    Returns DataFrame with ['request_id', 'item_id', 'score_ease_i2i', 'score_ease_u2i', 'score_markov'].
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
        .filter(pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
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
        .head(25)
        .select(["request_id", "microcat_id", "region_id", "item_id", "seed_w"])
    )

    off_parts = off_hist.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    req_parts = requests_df.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    seed_parts = user_seeds.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)

    ease_i_r, ease_i_i, ease_i_s = [], [], []
    ease_u_r, ease_u_i, ease_u_s = [], [], []
    mkv_r, mkv_i, mkv_s = [], [], []

    for key, r_df in req_parts.items():
        if key not in off_parts:
            continue
        h_df = off_parts[key]
        if h_df.height < 20:
            continue

        item_arr = h_df["item_id"].to_numpy()
        user_arr = h_df["user_id"].to_numpy()
        time_arr = h_df["event_time_offset_us"].to_numpy()
        etype_arr = h_df["etype"].to_numpy()

        uniq_items, item_idx = np.unique(item_arr, return_inverse=True)
        uniq_users, user_idx = np.unique(user_arr, return_inverse=True)
        n_items, n_users = len(uniq_items), len(uniq_users)
        if n_items < 10 or n_users < 10:
            continue

        age_days = (t_off - time_arr).astype(np.float32) / float(US_DAY)
        t_decay = np.exp(-age_days / 14.0).astype(np.float32)
        ev_w = np.where(etype_arr == 2, 4.0, np.where(etype_arr == 1, 2.5, 1.0)).astype(np.float32)

        req_id_arr = r_df["request_id"].to_numpy()
        anchor_arr = r_df["anchor_item_id"].to_numpy()
        rid_to_anc = dict(zip(req_id_arr, anchor_arr))

        # 1. Directed Chronological Markov (item_t -> item_{t+1,2} within 15 min)
        order = np.lexsort((time_arr, user_idx))
        u_o, i_o, t_o, e_o, td_o = user_idx[order], item_idx[order], time_arr[order], etype_arr[order], t_decay[order]
        src_list, dst_list, w_list = [], [], []
        for step in (1, 2):
            same_u = u_o[:-step] == u_o[step:]
            diff_i = i_o[:-step] != i_o[step:]
            dt_sec = (t_o[step:] - t_o[:-step]).astype(np.float32) / 1e6
            m = same_u & diff_i & (dt_sec >= 0) & (dt_sec <= 900.0)
            if np.any(m):
                dst_ev = np.where(e_o[step:][m] == 2, 5.0, np.where(e_o[step:][m] == 1, 2.5, 1.0)).astype(np.float32)
                w = (dst_ev * td_o[step:][m] / (1.0 + dt_sec[m] / 120.0) / step).astype(np.float32)
                src_list.append(i_o[:-step][m])
                dst_list.append(i_o[step:][m])
                w_list.append(w)

        if src_list:
            M = sparse.csr_matrix(
                (np.concatenate(w_list), (np.concatenate(src_list), np.concatenate(dst_list))),
                shape=(n_items, n_items),
                dtype=np.float32,
            )
            M.sum_duplicates()
            M_prob = sparse.diags((1.0 / (np.asarray(M.sum(axis=1)).ravel() + 2.0)).astype(np.float32)) @ M

            uniq_anc, inv_anc = np.unique(anchor_arr, return_inverse=True)
            pos = np.searchsorted(uniq_items, uniq_anc)
            vmask = (pos < n_items) & (uniq_items[np.minimum(pos, n_items - 1)] == uniq_anc)
            v_loc, v_orig = pos[vmask], np.where(vmask)[0]
            if len(v_loc) > 0:
                rr, cc, vv = _top_k_from_csr(M_prob[v_loc], 45)
                a_map = {}
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != v_loc[r_i]:
                        a_map.setdefault(v_orig[r_i], []).append((uniq_items[c_i], v_i))
                for rp, oa in enumerate(inv_anc):
                    if oa in a_map:
                        rid = req_id_arr[rp]
                        ps = a_map[oa]
                        mkv_r.extend([rid] * len(ps))
                        mkv_i.extend([p[0] for p in ps])
                        mkv_s.extend([p[1] for p in ps])

        # 2. EASE Closed-Form Autoencoder on top-2000 items/partition
        item_cnts = np.bincount(item_idx, minlength=n_items)
        if n_items <= ease_max_items:
            top_local = np.arange(n_items, dtype=np.int32)
        else:
            top_local = np.argpartition(item_cnts, -ease_max_items)[-ease_max_items:]
            top_local.sort()

        m_ease = len(top_local)
        if m_ease >= 15:
            remap = np.full(n_items, -1, dtype=np.int32)
            remap[top_local] = np.arange(m_ease, dtype=np.int32)
            e_item = remap[item_idx]
            emask = e_item >= 0

            X_ease = sparse.csr_matrix(
                ((t_decay[emask] * ev_w[emask]).astype(np.float32), (user_idx[emask], e_item[emask])),
                shape=(n_users, m_ease),
                dtype=np.float32,
            )
            X_ease.sum_duplicates()
            X_ease.data = np.log1p(X_ease.data)

            G = (X_ease.T @ X_ease).toarray().astype(np.float32)
            G[np.diag_indices(m_ease)] += ease_reg
            P = np.linalg.inv(G)
            diag_P = np.diag(P).copy()
            B = -P / diag_P[None, :]
            np.fill_diagonal(B, 0.0)
            ease_orig_items = uniq_items[top_local]

            uniq_anc, inv_anc = np.unique(anchor_arr, return_inverse=True)
            epos = np.searchsorted(ease_orig_items, uniq_anc)
            evmask = (epos < m_ease) & (ease_orig_items[np.minimum(epos, m_ease - 1)] == uniq_anc)
            ev_loc, ev_orig = epos[evmask], np.where(evmask)[0]
            if len(ev_loc) > 0:
                a_map = {}
                K_E = min(45, m_ease - 1)
                for idx_r, loc_a in enumerate(ev_loc):
                    row_b = B[loc_a]
                    top_c = np.argpartition(row_b, -K_E)[-K_E:]
                    top_c = top_c[np.argsort(row_b[top_c])[::-1]]
                    a_map[ev_orig[idx_r]] = [(ease_orig_items[c], float(row_b[c])) for c in top_c if row_b[c] > 0]
                for rp, oa in enumerate(inv_anc):
                    if oa in a_map:
                        rid = req_id_arr[rp]
                        ps = a_map[oa]
                        ease_i_r.extend([rid] * len(ps))
                        ease_i_i.extend([p[0] for p in ps])
                        ease_i_s.extend([p[1] for p in ps])

            if key in seed_parts:
                sd = seed_parts[key]
                s_rids, s_items, s_ws = sd["request_id"].to_numpy(), sd["item_id"].to_numpy(), sd["seed_w"].to_numpy()
                sp = np.searchsorted(ease_orig_items, s_items)
                sv = (sp < m_ease) & (ease_orig_items[np.minimum(sp, m_ease - 1)] == s_items)
                if np.any(sv):
                    uniq_sr, sr_inv = np.unique(s_rids[sv], return_inverse=True)
                    Q = sparse.csr_matrix((s_ws[sv], (sr_inv, sp[sv])), shape=(len(uniq_sr), m_ease), dtype=np.float32)
                    Q = sparse.diags((1.0 / (np.asarray(Q.sum(axis=1)).ravel() + 1e-8)).astype(np.float32)) @ Q
                    scores_mat = Q @ B
                    K_U = min(55, m_ease - 1)
                    for r_i in range(len(uniq_sr)):
                        row_s = scores_mat[r_i]
                        top_c = np.argpartition(row_s, -K_U)[-K_U:]
                        top_c = top_c[np.argsort(row_s[top_c])[::-1]]
                        rid = uniq_sr[r_i]
                        anc_it = rid_to_anc[rid]
                        for c in top_c:
                            if row_s[c] <= 0:
                                continue
                            cit = ease_orig_items[c]
                            if cit != anc_it:
                                ease_u_r.append(rid)
                                ease_u_i.append(cit)
                                ease_u_s.append(float(row_s[c]))

    em_cols = ["score_ease_i2i", "score_ease_u2i", "score_markov"]
    dfs = []
    for col, (rl, il, sl) in [
        ("score_ease_i2i", (ease_i_r, ease_i_i, ease_i_s)),
        ("score_ease_u2i", (ease_u_r, ease_u_i, ease_u_s)),
        ("score_markov", (mkv_r, mkv_i, mkv_s)),
    ]:
        if il:
            d = pl.DataFrame({"request_id": rl, "item_id": np.array(il, dtype=np.int32), col: np.array(sl, dtype=np.float32)})
            missing = [pl.lit(0.0, dtype=pl.Float32).alias(c) for c in em_cols if c != col]
            dfs.append(d.with_columns(missing).select(["request_id", "item_id"] + em_cols))

    if not dfs:
        return pl.DataFrame({
            "request_id": pl.Series([], dtype=pl.String),
            "item_id": pl.Series([], dtype=pl.Int32),
            "score_ease_i2i": pl.Series([], dtype=pl.Float32),
            "score_ease_u2i": pl.Series([], dtype=pl.Float32),
            "score_markov": pl.Series([], dtype=pl.Float32),
        })

    em_df = (
        pl.concat(dfs, how="vertical")
        .group_by(["request_id", "item_id"])
        .agg([pl.col(c).max() for c in em_cols])
        .join(requests_df.select(["request_id", "user_id", "anchor_item_id"]), on="request_id", how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("was_msg").is_null())
        .drop(["user_id", "anchor_item_id", "was_msg"])
    )
    print(f"  EASE+Markov done: {em_df.height:,} pairs in {time.time()-t0:.1f}s", flush=True)
    return em_df


def merge_v4_with_ease_markov(cands_v4: pl.DataFrame, em_df: pl.DataFrame, max_candidates: int = 180) -> pl.DataFrame:
    """Merge v4 candidates with EASE + Directed Markov and compute updated RRF & ranks."""
    v4_cols = [c for c in cands_v4.columns if c not in ("request_id", "item_id")]
    em_cols = ["score_ease_i2i", "score_ease_u2i", "score_markov"]

    m = cands_v4.join(em_df, on=["request_id", "item_id"], how="full", coalesce=True)
    fill_exprs = []
    for c in v4_cols:
        if c.startswith("rk_"):
            fill_exprs.append(pl.col(c).fill_null(9999))
        else:
            fill_exprs.append(pl.col(c).fill_null(0.0))
    for c in em_cols:
        fill_exprs.append(pl.col(c).fill_null(0.0))
    m = m.with_columns(fill_exprs)

    m = m.with_columns([
        pl.when(pl.col(c) > 0)
        .then(pl.col(c).rank("ordinal", descending=True).over("request_id"))
        .otherwise(pl.lit(9999, dtype=pl.UInt32))
        .alias(f"rk_{c[6:]}")
        for c in em_cols
    ])

    # Add EASE + Markov RRF contribution to stage1_rrf
    m = m.with_columns(
        (
            pl.col("stage1_rrf")
            + pl.when(pl.col("score_ease_u2i") > 0).then(pl.lit(2.4, dtype=pl.Float32) / (pl.col("rk_ease_u2i").cast(pl.Float32) + 8.0)).otherwise(0.0)
            + pl.when(pl.col("score_ease_i2i") > 0).then(pl.lit(2.0, dtype=pl.Float32) / (pl.col("rk_ease_i2i").cast(pl.Float32) + 8.0)).otherwise(0.0)
            + pl.when(pl.col("score_markov") > 0).then(pl.lit(1.6, dtype=pl.Float32) / (pl.col("rk_markov").cast(pl.Float32) + 8.0)).otherwise(0.0)
        ).alias("stage1_rrf")
    )

    m = (
        m.sort(["request_id", "stage1_rrf"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(max_candidates)
    )
    return m
