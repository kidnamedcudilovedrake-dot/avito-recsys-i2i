import os
import time
import numpy as np
import polars as pl
from scipy import sparse

US_HOUR = 3600 * 1_000_000
US_DAY = 24 * US_HOUR
SESSION_GAP_US = 30 * 60 * 1_000_000  # 30 minutes


def _top_k_from_csr(mat: sparse.csr_matrix, k: int):
    """Extract top-k (col_idx, value) per row from a CSR matrix."""
    n_rows = mat.shape[0]
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    out_rows = []
    out_cols = []
    out_vals = []

    for i in range(n_rows):
        start, end = indptr[i], indptr[i + 1]
        if start == end:
            continue
        row_cols = indices[start:end]
        row_vals = data[start:end]
        if len(row_vals) > k:
            top_idx = np.argpartition(row_vals, -k)[-k:]
            top_idx = top_idx[np.argsort(row_vals[top_idx])[::-1]]
            row_cols = row_cols[top_idx]
            row_vals = row_vals[top_idx]
        else:
            order = np.argsort(row_vals)[::-1]
            row_cols = row_cols[order]
            row_vals = row_vals[order]
        out_rows.append(np.full(len(row_cols), i, dtype=np.int32))
        out_cols.append(row_cols.astype(np.int32))
        out_vals.append(row_vals.astype(np.float32))

    if not out_rows:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    return np.concatenate(out_rows), np.concatenate(out_cols), np.concatenate(out_vals)


def generate_candidates_for_slice(
    requests_df: pl.DataFrame,
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    max_candidates: int = 150,
    i2i_window_days: int = 28,
    causal_offline_gap_hours: int = 6,
) -> pl.DataFrame:
    """
    Leak-free multi-source candidate generation for a given (requests_df, t_cut).

    Strict causality:
      - Offline i2i & popularity indices are built ONLY on history with
        `event_time_offset_us < t_cut - causal_offline_gap_hours` (zero leakage
        into the 6-hour request window [t_cut - 6h, t_cut]).
      - Online user history (revisit + u2i2i seed items + already-messaged filter)
        uses ONLY events with `event_time_offset_us <= anchor_view_offset_us`.
      - All candidates are active catalog items in the same (microcat_id, region_id),
        excluding anchor_item_id and items already messaged by user <= anchor_view_offset_us.
    """
    t0 = time.time()
    t_offline_end = t_cut - causal_offline_gap_hours * US_HOUR
    t_i2i_start = t_offline_end - i2i_window_days * US_DAY

    if "microcat_id" not in requests_df.columns:
        requests_df = requests_df.join(
            catalog.rename({"item_id": "anchor_item_id"}),
            on="anchor_item_id",
            how="left",
        )

    req_users = requests_df.select("user_id").unique()
    req_mr = requests_df.select(["microcat_id", "region_id"]).unique()

    hist_scan = pl.scan_parquet(history_path)

    # ------------------------------------------------------------------
    # 1. Load ONLINE user history for request users (<= t_cut, filtered
    #    per-request to <= anchor_view_offset_us for strict causality!)
    # ------------------------------------------------------------------
    print("  [1/4] Loading causal user histories & messaged-item exclusions...")
    user_hist = (
        hist_scan.filter(pl.col("event_time_offset_us") <= t_cut)
        .join(req_users.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(
            catalog.lazy().select(["item_id", "microcat_id", "region_id", "location_id"]),
            on="item_id",
            how="inner",
        )
        .collect()
    )

    user_msgs_all = (
        user_hist.filter(pl.col("event_type") == "first_text_message")
        .group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").min().alias("first_msg_t"))
    )

    # ------------------------------------------------------------------
    # SOURCE 1: User Revisit (strictly <= anchor_view_offset_us, not messaged)
    # ------------------------------------------------------------------
    user_non_msg = user_hist.filter(pl.col("event_type") != "first_text_message")
    revisit_raw = (
        requests_df.select([
            "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us",
            "microcat_id", "region_id", "location_id",
        ])
        .join(
            user_non_msg.rename({"location_id": "cand_location_id"}),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(
            (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .group_by(["request_id", "user_id", "anchor_view_offset_us", "item_id"])
        .agg([
            (pl.col("event_type") == "favorite").sum().alias("u_fav_cnt"),
            (pl.col("event_type") == "view").sum().alias("u_view_cnt"),
            pl.col("event_time_offset_us").max().alias("u_last_t"),
            (pl.col("location_id") == pl.col("cand_location_id")).first().alias("same_loc"),
        ])
        .with_columns(
            (
                (pl.col("u_fav_cnt") > 0).cast(pl.Float32) * 3.0
                + (1.0 + pl.col("u_view_cnt").cast(pl.Float32)).log()
                + pl.col("same_loc").cast(pl.Float32) * 0.5
                + (
                    -((pl.col("anchor_view_offset_us") - pl.col("u_last_t")).cast(pl.Float64) / (3.0 * US_DAY))
                ).exp().cast(pl.Float32) * 2.0
            ).alias("score_revisit")
        )
    )
    revisit_df = (
        revisit_raw.join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("first_msg_t").is_null())
        .select(["request_id", "item_id", "score_revisit"])
        .sort(["request_id", "score_revisit"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(60)
    )
    print(f"    Source 1 (revisit): {revisit_df.height:,} pairs ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 2. Load OFFLINE history strictly < t_offline_end for active (microcat, region)
    # ------------------------------------------------------------------
    print("  [2/4] Loading offline history for active (microcat, region) pairs...")
    t1 = time.time()
    cat_active = (
        catalog.lazy()
        .join(req_mr.lazy(), on=["microcat_id", "region_id"], how="inner")
        .select(["item_id", "microcat_id", "region_id", "location_id"])
    )

    off_hist = (
        hist_scan.filter(
            (pl.col("event_time_offset_us") >= t_i2i_start)
            & (pl.col("event_time_offset_us") < t_offline_end)
        )
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(cat_active, on="item_id", how="inner")
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message")
            .then(pl.lit(2, dtype=pl.Int8))
            .when(pl.col("event_type") == "favorite")
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("etype")
        )
        .drop("event_type")
        .collect()
    )
    print(f"    Loaded offline history: {off_hist.height:,} rows in {time.time()-t1:.1f}s")

    # ------------------------------------------------------------------
    # SOURCE 6: Popular / Trending in (microcat, location) & (microcat, region)
    # ------------------------------------------------------------------
    print("  [3/4] Computing location/region trending candidates...")
    t2 = time.time()
    off_pop = (
        off_hist.filter(pl.col("event_time_offset_us") >= t_offline_end - 7 * US_DAY)
        .with_columns(
            (
                pl.when(pl.col("etype") == 2).then(8.0)
                .when(pl.col("etype") == 1).then(2.5)
                .otherwise(0.3)
                * (
                    -((t_offline_end - pl.col("event_time_offset_us")).cast(pl.Float64) / (2.5 * US_DAY))
                ).exp()
            ).cast(pl.Float32).alias("pop_w")
        )
        .group_by(["microcat_id", "region_id", "location_id", "item_id"])
        .agg(pl.col("pop_w").sum().alias("score_pop"))
    )

    top_loc = (
        off_pop.sort(["microcat_id", "location_id", "score_pop"], descending=[False, False, True])
        .group_by(["microcat_id", "location_id"], maintain_order=True)
        .head(30)
        .select(["microcat_id", "location_id", "item_id", "score_pop"])
        .rename({"score_pop": "score_pop_loc"})
    )
    top_reg = (
        off_pop.sort(["microcat_id", "region_id", "score_pop"], descending=[False, False, True])
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .head(25)
        .select(["microcat_id", "region_id", "item_id", "score_pop"])
        .rename({"score_pop": "score_pop_reg"})
    )

    pop_loc_df = (
        requests_df.select(["request_id", "anchor_item_id", "microcat_id", "location_id"])
        .join(top_loc, on=["microcat_id", "location_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select(["request_id", "item_id", "score_pop_loc"])
    )
    pop_reg_df = (
        requests_df.select(["request_id", "anchor_item_id", "microcat_id", "region_id"])
        .join(top_reg, on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select(["request_id", "item_id", "score_pop_reg"])
    )
    print(f"    Source 6 (pop_loc={pop_loc_df.height:,}, pop_reg={pop_reg_df.height:,}) in {time.time()-t2:.1f}s")

    # ------------------------------------------------------------------
    # SOURCES 2-5: Partitioned Sparse i2i (Cosine, Session, View->Msg)
    #              + u2i2i_cos & u2i2i_ses (using user's causal recent items)
    # ------------------------------------------------------------------
    print("  [4/4] Computing partitioned i2i (cos, ses, v2m) + u2i2i (cos, ses)...")
    t3 = time.time()

    # User's causal recent seed items (top 20 per request in same microcat & region)
    user_seeds = (
        requests_df.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", "microcat_id", "region_id"])
        .join(
            user_hist.select(["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "region_id"]),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(
            (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .group_by(["request_id", "microcat_id", "region_id", "anchor_view_offset_us", "item_id"])
        .agg([
            pl.col("event_time_offset_us").max().alias("last_t"),
            pl.when(pl.col("event_type") == "first_text_message").then(3.0)
            .when(pl.col("event_type") == "favorite").then(2.2)
            .otherwise(1.0).max().alias("ev_w"),
        ])
        .with_columns(
            (
                pl.col("ev_w")
                * (-((pl.col("anchor_view_offset_us") - pl.col("last_t")).cast(pl.Float64) / (4.0 * US_DAY))).exp()
            ).cast(pl.Float32).alias("seed_w")
        )
        .sort(["request_id", "seed_w"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(20)
        .select(["request_id", "microcat_id", "region_id", "item_id", "seed_w"])
    )

    off_parts = off_hist.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    req_parts = requests_df.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    seed_parts = user_seeds.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)

    cos_req_ids, cos_items, cos_scores = [], [], []
    ses_req_ids, ses_items, ses_scores = [], [], []
    v2m_req_ids, v2m_items, v2m_scores = [], [], []
    u2i_cos_rids, u2i_cos_items, u2i_cos_scores = [], [], []
    u2i_ses_rids, u2i_ses_items, u2i_ses_scores = [], [], []

    for key, r_df in req_parts.items():
        if key not in off_parts:
            continue
        h_df = off_parts[key]
        if h_df.height < 2:
            continue

        item_arr = h_df["item_id"].to_numpy()
        user_arr = h_df["user_id"].to_numpy()
        time_arr = h_df["event_time_offset_us"].to_numpy()
        etype_arr = h_df["etype"].to_numpy()

        uniq_items, item_idx = np.unique(item_arr, return_inverse=True)
        uniq_users, user_idx = np.unique(user_arr, return_inverse=True)
        n_items = len(uniq_items)
        n_users = len(uniq_users)
        if n_items < 2 or n_users < 2:
            continue

        age_days = (t_offline_end - time_arr).astype(np.float32) / float(US_DAY)
        t_decay = np.exp(-age_days / 12.0).astype(np.float32)
        ev_w = np.where(etype_arr == 2, 5.0, np.where(etype_arr == 1, 2.5, 1.0)).astype(np.float32)

        u_counts = np.bincount(user_idx, minlength=n_users).astype(np.float32)
        u_iuf = (1.0 / np.sqrt(u_counts + 4.0)).astype(np.float32)
        w_all = (t_decay * ev_w * u_iuf[user_idx]).astype(np.float32)

        U = sparse.csr_matrix((w_all, (item_idx, user_idx)), shape=(n_items, n_users), dtype=np.float32)
        U.sum_duplicates()
        row_sq = np.asarray(U.power(2).sum(axis=1)).ravel()
        row_norm = np.power(row_sq + 1e-8, 0.375) + 0.5
        U_norm = sparse.diags((1.0 / row_norm).astype(np.float32)) @ U

        msg_mask = etype_arr >= 1
        has_msg = np.any(msg_mask)
        if has_msg:
            m_w = (
                np.where(etype_arr[msg_mask] == 2, 1.0, 0.3)
                * np.exp(-age_days[msg_mask] / 8.0)
                * u_iuf[user_idx[msg_mask]]
            ).astype(np.float32)
            U_msg = sparse.csr_matrix(
                (m_w, (item_idx[msg_mask], user_idx[msg_mask])),
                shape=(n_items, n_users),
                dtype=np.float32,
            )
            U_msg.sum_duplicates()
            m_row_sq = np.asarray(U_msg.power(2).sum(axis=1)).ravel()
            m_norm = np.power(m_row_sq + 1e-8, 0.3) + 0.5
            U_msg_norm = sparse.diags((1.0 / m_norm).astype(np.float32)) @ U_msg

        # 30-min session matrix S
        order = np.lexsort((time_arr, user_idx))
        u_s = user_idx[order]
        t_s = time_arr[order]
        i_s = item_idx[order]
        w_s = (
            np.exp(-age_days[order] / 9.0)
            * np.where(etype_arr[order] == 2, 3.0, np.where(etype_arr[order] == 1, 2.0, 1.0))
        ).astype(np.float32)
        new_ses = np.empty(len(u_s), dtype=np.bool_)
        new_ses[0] = True
        new_ses[1:] = (u_s[1:] != u_s[:-1]) | ((t_s[1:] - t_s[:-1]) > SESSION_GAP_US)
        ses_idx = np.cumsum(new_ses, dtype=np.int32) - 1
        n_ses = int(ses_idx[-1]) + 1
        ses_len = np.bincount(ses_idx, minlength=n_ses).astype(np.float32)
        ses_iuf = (1.0 / np.sqrt(ses_len + 2.0)).astype(np.float32)
        S = sparse.csr_matrix((w_s * ses_iuf[ses_idx], (i_s, ses_idx)), shape=(n_items, n_ses), dtype=np.float32)
        S.sum_duplicates()
        s_sq = np.asarray(S.power(2).sum(axis=1)).ravel()
        s_norm = np.power(s_sq + 1e-8, 0.375) + 0.5
        S_norm = sparse.diags((1.0 / s_norm).astype(np.float32)) @ S

        req_id_arr = r_df["request_id"].to_numpy()
        anchor_arr = r_df["anchor_item_id"].to_numpy()
        uniq_anchors, inv_anchor = np.unique(anchor_arr, return_inverse=True)

        pos = np.searchsorted(uniq_items, uniq_anchors)
        valid_mask = (pos < n_items) & (uniq_items[np.minimum(pos, n_items - 1)] == uniq_anchors)
        valid_anchor_local = pos[valid_mask]
        valid_anchor_orig_idx = np.where(valid_mask)[0]

        if len(valid_anchor_local) > 0:
            CHUNK = 4096
            a_to_cos, a_to_ses, a_to_v2m = {}, {}, {}

            for c0 in range(0, len(valid_anchor_local), CHUNK):
                c_loc = valid_anchor_local[c0:c0 + CHUNK]
                c_orig = valid_anchor_orig_idx[c0:c0 + CHUNK]

                sim_cos = U_norm[c_loc] @ U_norm.T
                rr, cc, vv = _top_k_from_csr(sim_cos, 70)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != c_loc[r_i]:
                        a_to_cos.setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

                sim_ses = S_norm[c_loc] @ S_norm.T
                rr, cc, vv = _top_k_from_csr(sim_ses, 60)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != c_loc[r_i]:
                        a_to_ses.setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

                if has_msg:
                    sim_v2m = U_norm[c_loc] @ U_msg_norm.T
                    rr, cc, vv = _top_k_from_csr(sim_v2m, 60)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if c_i != c_loc[r_i]:
                            a_to_v2m.setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

            for req_pos, orig_a in enumerate(inv_anchor):
                rid = req_id_arr[req_pos]
                if orig_a in a_to_cos:
                    pairs_c = a_to_cos[orig_a]
                    cos_req_ids.extend([rid] * len(pairs_c))
                    cos_items.extend([p[0] for p in pairs_c])
                    cos_scores.extend([p[1] for p in pairs_c])
                if orig_a in a_to_ses:
                    pairs_s = a_to_ses[orig_a]
                    ses_req_ids.extend([rid] * len(pairs_s))
                    ses_items.extend([p[0] for p in pairs_s])
                    ses_scores.extend([p[1] for p in pairs_s])
                if orig_a in a_to_v2m:
                    pairs_m = a_to_v2m[orig_a]
                    v2m_req_ids.extend([rid] * len(pairs_m))
                    v2m_items.extend([p[0] for p in pairs_m])
                    v2m_scores.extend([p[1] for p in pairs_m])

        # Source 4 & 5: u2i2i_cos AND u2i2i_ses (subtracting self-similarity on seed items!)
        if key in seed_parts:
            sd = seed_parts[key]
            s_rids = sd["request_id"].to_numpy()
            s_items = sd["item_id"].to_numpy()
            s_ws = sd["seed_w"].to_numpy()

            s_pos = np.searchsorted(uniq_items, s_items)
            s_valid = (s_pos < n_items) & (uniq_items[np.minimum(s_pos, n_items - 1)] == s_items)
            if np.any(s_valid):
                s_rids = s_rids[s_valid]
                s_loc = s_pos[s_valid]
                s_ws = s_ws[s_valid]

                uniq_sr, sr_inv = np.unique(s_rids, return_inverse=True)
                n_sr = len(uniq_sr)
                Q = sparse.csr_matrix((s_ws, (sr_inv, s_loc)), shape=(n_sr, n_items), dtype=np.float32)
                q_sum = np.asarray(Q.sum(axis=1)).ravel() + 1e-8
                Q = sparse.diags((1.0 / q_sum).astype(np.float32)) @ Q

                rid_to_anchor = dict(zip(req_id_arr, anchor_arr))
                sr_anchors = np.array([rid_to_anchor[r] for r in uniq_sr], dtype=np.int32)

                # Precompute diagonal self-similarity of U_norm and S_norm to subtract seed self-hits
                u_diag = np.asarray(U_norm.power(2).sum(axis=1)).ravel().astype(np.float32)
                s_diag = np.asarray(S_norm.power(2).sum(axis=1)).ravel().astype(np.float32)

                CHUNK = 4096
                for c0 in range(0, n_sr, CHUNK):
                    Q_sub = Q[c0:c0 + CHUNK]

                    # u2i2i_cos: user-level co-visitation + view2msg (with self-similarity removed!)
                    sim_uc = (Q_sub @ U_norm) @ U_norm.T
                    sim_uc = sim_uc - Q_sub.multiply(u_diag)
                    if has_msg:
                        sim_uc = sim_uc + 0.6 * ((Q_sub @ U_norm) @ U_msg_norm.T)
                    rr, cc, vv = _top_k_from_csr(sim_uc, 80)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            u2i_cos_rids.append(uniq_sr[c0 + r_i])
                            u2i_cos_items.append(cand_it)
                            u2i_cos_scores.append(v_i)

                    # u2i2i_ses: 30-min session co-visitation (with self-similarity removed!)
                    sim_us = (Q_sub @ S_norm) @ S_norm.T
                    sim_us = sim_us - Q_sub.multiply(s_diag)
                    rr, cc, vv = _top_k_from_csr(sim_us, 60)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            u2i_ses_rids.append(uniq_sr[c0 + r_i])
                            u2i_ses_items.append(cand_it)
                            u2i_ses_scores.append(v_i)

    print(
        f"    i2i done in {time.time()-t3:.1f}s | cos={len(cos_items):,} ses={len(ses_items):,} "
        f"v2m={len(v2m_items):,} u2i_cos={len(u2i_cos_items):,} u2i_ses={len(u2i_ses_items):,}"
    )

    # ------------------------------------------------------------------
    # Merge all candidate sources & enforce strict eligibility
    # ------------------------------------------------------------------
    dfs = []
    if revisit_df.height > 0:
        dfs.append(revisit_df.with_columns(pl.col("item_id").cast(pl.Int32)))
    if cos_items:
        dfs.append(pl.DataFrame({"request_id": cos_req_ids, "item_id": np.array(cos_items, dtype=np.int32), "score_i2i_cos": np.array(cos_scores, dtype=np.float32)}))
    if ses_items:
        dfs.append(pl.DataFrame({"request_id": ses_req_ids, "item_id": np.array(ses_items, dtype=np.int32), "score_i2i_ses": np.array(ses_scores, dtype=np.float32)}))
    if v2m_items:
        dfs.append(pl.DataFrame({"request_id": v2m_req_ids, "item_id": np.array(v2m_items, dtype=np.int32), "score_i2i_v2m": np.array(v2m_scores, dtype=np.float32)}))
    if u2i_cos_items:
        dfs.append(pl.DataFrame({"request_id": u2i_cos_rids, "item_id": np.array(u2i_cos_items, dtype=np.int32), "score_u2i_cos": np.array(u2i_cos_scores, dtype=np.float32)}))
    if u2i_ses_items:
        dfs.append(pl.DataFrame({"request_id": u2i_ses_rids, "item_id": np.array(u2i_ses_items, dtype=np.int32), "score_u2i_ses": np.array(u2i_ses_scores, dtype=np.float32)}))
    if pop_loc_df.height > 0:
        dfs.append(pop_loc_df.with_columns(pl.col("item_id").cast(pl.Int32)))
    if pop_reg_df.height > 0:
        dfs.append(pop_reg_df.with_columns(pl.col("item_id").cast(pl.Int32)))

    all_cols = [
        "score_revisit", "score_i2i_cos", "score_i2i_ses", "score_i2i_v2m",
        "score_u2i_cos", "score_u2i_ses", "score_pop_loc", "score_pop_reg",
    ]
    norm_dfs = []
    for d in dfs:
        missing = [pl.lit(0.0, dtype=pl.Float32).alias(c) for c in all_cols if c not in d.columns]
        norm_dfs.append(d.with_columns(missing).select(["request_id", "item_id"] + all_cols))

    cands = (
        pl.concat(norm_dfs, how="vertical")
        .group_by(["request_id", "item_id"])
        .agg([pl.col(c).max() for c in all_cols])
    )

    # Strict eligibility check: exclude anchor_item_id and any item messaged in history (<= t_cut)
    cands = (
        cands.join(
            requests_df.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]),
            on="request_id",
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("first_msg_t").is_null())
        .drop(["user_id", "anchor_item_id", "anchor_view_offset_us", "first_msg_t"])
    )

    # Compute scale-invariant Reciprocal Rank Fusion (RRF) across all sources for Stage-1 ranking & pruning
    rrf_weights = {
        "score_revisit": 4.0,
        "score_u2i_cos": 2.5,
        "score_u2i_ses": 2.0,
        "score_i2i_cos": 1.8,
        "score_i2i_ses": 1.5,
        "score_i2i_v2m": 1.5,
        "score_pop_loc": 0.45,
        "score_pop_reg": 0.25,
    }
    rank_exprs = [
        pl.when(pl.col(c) > 0)
        .then(pl.col(c).rank("ordinal", descending=True).over("request_id"))
        .otherwise(pl.lit(9999, dtype=pl.UInt32))
        .alias(f"rk_{c[6:]}")
        for c in all_cols
    ]
    cands = cands.with_columns(rank_exprs)

    rrf_expr = pl.lit(0.0, dtype=pl.Float32)
    for c, w in rrf_weights.items():
        rk_col = f"rk_{c[6:]}"
        rrf_expr = rrf_expr + pl.when(pl.col(c) > 0).then(pl.lit(w, dtype=pl.Float32) / (pl.col(rk_col).cast(pl.Float32) + 8.0)).otherwise(0.0)

    cands = cands.with_columns(rrf_expr.alias("stage1_rrf"))

    cands = (
        cands.sort(["request_id", "stage1_rrf"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(max_candidates)
    )
    print(f"  Total merged candidates: {cands.height:,} ({cands.height/requests_df.height:.1f}/req) in {time.time()-t0:.1f}s")
    return cands


if __name__ == "__main__":
    from metrics import evaluate_predictions

    catalog = pl.read_parquet("data/catalog.parquet")
    val_reqs = pl.read_parquet("work/slices/val_requests.parquet")
    val_tgts = pl.read_parquet("work/slices/val_targets.parquet")

    cands = generate_candidates_for_slice(val_reqs, t_cut=-US_DAY, catalog=catalog, max_candidates=150)
    os.makedirs("work/cands", exist_ok=True)
    cands.write_parquet("work/cands/val_cands.parquet")

    print("\n=== STAGE-1 v2 CANDIDATE GENERATION EVALUATION (VAL, t_cut=-1d) ===")
    ranked = cands.with_columns(
        pl.col("stage1_rrf").rank("ordinal", descending=True).over("request_id").alias("rank")
    )
    res = evaluate_predictions(ranked.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=100)
    res150 = evaluate_predictions(ranked.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=150)
    print(
        f"  [COMBINED RRF v2] NDCG@10={res['ndcg@10']:.5f} | HR@10={res['hitrate@10']:.5f} | "
        f"R@10={res['recall@10']:.5f} | R@50={res['recall@50']:.5f} | R@100={res['recall@100']:.5f} | R@150={res150['recall@150']:.5f}"
    )

    for col in [
        "score_revisit", "score_u2i_cos", "score_u2i_ses",
        "score_i2i_cos", "score_i2i_ses", "score_i2i_v2m", "score_pop_loc", "score_pop_reg",
    ]:
        sub = cands.filter(pl.col(col) > 0).with_columns(
            pl.col(col).rank("ordinal", descending=True).over("request_id").alias("rank")
        )
        r = evaluate_predictions(sub.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=100)
        print(f"  [{col:16s}] NDCG@10={r['ndcg@10']:.5f} | R@10={r['recall@10']:.5f} | R@50={r['recall@50']:.5f} | R@100={r['recall@100']:.5f}")
