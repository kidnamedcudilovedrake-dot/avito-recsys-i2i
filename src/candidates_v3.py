import os
import time
import numpy as np
import polars as pl
from scipy import sparse

US_HOUR = 3600 * 1_000_000
US_DAY = 24 * US_HOUR
SES30_GAP_US = 30 * 60 * 1_000_000  # 30 minutes
SES5_GAP_US = 5 * 60 * 1_000_000    # 5 minutes


def _top_k_from_csr(mat: sparse.csr_matrix, k: int):
    """Extract top-k (row, col, val) per row from a CSR matrix."""
    n_rows = mat.shape[0]
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    out_rows, out_cols, out_vals = [], [], []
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
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return np.concatenate(out_rows), np.concatenate(out_cols), np.concatenate(out_vals)


def _top_k_same_loc_from_csr(mat: sparse.csr_matrix, row_locs: np.ndarray, col_locs: np.ndarray, k: int):
    """Extract top-k (row, col, val) per row restricting strictly to col_locs[col] == row_locs[row]."""
    n_rows = mat.shape[0]
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    out_rows, out_cols, out_vals = [], [], []
    for i in range(n_rows):
        start, end = indptr[i], indptr[i + 1]
        if start == end:
            continue
        row_cols = indices[start:end]
        mask = col_locs[row_cols] == row_locs[i]
        if not np.any(mask):
            continue
        row_cols = row_cols[mask]
        row_vals = data[start:end][mask]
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
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return np.concatenate(out_rows), np.concatenate(out_cols), np.concatenate(out_vals)


def _build_session_matrix(user_idx, time_arr, item_idx, age_days, etype_arr, n_items, gap_us, half_life_days):
    order = np.lexsort((time_arr, user_idx))
    u_s = user_idx[order]
    t_s = time_arr[order]
    i_s = item_idx[order]
    w_s = (
        np.exp(-age_days[order] / half_life_days)
        * np.where(etype_arr[order] == 2, 3.5, np.where(etype_arr[order] == 1, 2.2, 1.0))
    ).astype(np.float32)
    new_ses = np.empty(len(u_s), dtype=np.bool_)
    new_ses[0] = True
    new_ses[1:] = (u_s[1:] != u_s[:-1]) | ((t_s[1:] - t_s[:-1]) > gap_us)
    ses_idx = np.cumsum(new_ses, dtype=np.int32) - 1
    n_ses = int(ses_idx[-1]) + 1
    ses_len = np.bincount(ses_idx, minlength=n_ses).astype(np.float32)
    ses_iuf = (1.0 / np.sqrt(ses_len + 1.5)).astype(np.float32)
    S = sparse.csr_matrix((w_s * ses_iuf[ses_idx], (i_s, ses_idx)), shape=(n_items, n_ses), dtype=np.float32)
    S.sum_duplicates()
    s_sq = np.asarray(S.power(2).sum(axis=1)).ravel()
    s_norm = np.power(s_sq + 1e-8, 0.375) + 0.5
    S_norm = sparse.diags((1.0 / s_norm).astype(np.float32)) @ S
    s_diag = np.asarray(S_norm.power(2).sum(axis=1)).ravel().astype(np.float32)
    return S_norm, s_diag


def generate_candidates_v3(
    requests_df: pl.DataFrame,
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    max_candidates: int = 180,
    i2i_window_days: int = 28,
    causal_offline_gap_hours: int = 6,
) -> pl.DataFrame:
    """
    v3 Leak-Free Multi-Source Candidate Generation:
      - Offline i2i (< t_cut - 6h):
          1) i2i_cos (28d user-level cosine)
          2) i2i_ses30 (30-min session)
          3) i2i_ses5 (5-min tight session)
          4) i2i_v2m (directed view -> message/favorite)
          5) i2i_loc (same-location i2i!)
          6) u2i_cos, u2i_ses5, u2i_loc (user's causal recent items -> i2i, self-sim removed!)
          7) u_msg_i2i (user's previously messaged items -> i2i!)
      - Online causal user revisit (<= anchor_view_offset_us, excluding messaged <= t_cut)
      - Nearline Hourly Causal Freshness (strictly < floor_hour(anchor_view_offset_us)):
          8) nl_pop_loc (hourly fresh trending in same (microcat, location) over last 24h)
          9) nl_pop_reg (hourly fresh trending in same (microcat, region) over last 24h)
      - Offline 7d popularity fallback (pop_loc, pop_reg)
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

    # Compute causal hour bucket for each request: floor_hour(anchor_view_offset_us)
    # Every event strictly < req_hour_floor is guaranteed < anchor_view_offset_us (0% leak!)
    requests_df = requests_df.with_columns(
        ((pl.col("anchor_view_offset_us") // US_HOUR) * US_HOUR).alias("req_hour_floor")
    )

    req_users = requests_df.select("user_id").unique()
    req_mr = requests_df.select(["microcat_id", "region_id"]).unique()
    hist_scan = pl.scan_parquet(history_path)

    # ------------------------------------------------------------------
    # 1. Load ONLINE user history (<= t_cut) + full-history messaged exclusion
    # ------------------------------------------------------------------
    print("  [1/5] Loading causal user histories & full-history messaged exclusions...", flush=True)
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

    # Strict Stepik rule: exclude any item messaged by user anywhere in history <= t_cut
    user_msgs_all = (
        user_hist.filter(pl.col("event_type") == "first_text_message")
        .select(["user_id", "item_id"])
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("was_msg"))
    )

    # SOURCE 1: User Revisit (strictly <= anchor_view_offset_us, not messaged <= t_cut)
    user_non_msg = user_hist.filter(pl.col("event_type") != "first_text_message")
    revisit_df = (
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
        .join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("was_msg").is_null())
        .group_by(["request_id", "anchor_view_offset_us", "item_id"])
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
                + (-((pl.col("anchor_view_offset_us") - pl.col("u_last_t")).cast(pl.Float64) / (3.0 * US_DAY))).exp().cast(pl.Float32) * 2.0
            ).alias("score_revisit")
        )
        .select(["request_id", "item_id", "score_revisit"])
        .sort(["request_id", "score_revisit"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(60)
    )
    print(f"    Source 1 (revisit): {revisit_df.height:,} pairs ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2. Load OFFLINE history (< t_offline_end) for active (microcat, region)
    # ------------------------------------------------------------------
    print("  [2/5] Loading offline history (< t_cut - 6h)...", flush=True)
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
            pl.when(pl.col("event_type") == "first_text_message").then(pl.lit(2, dtype=pl.Int8))
            .when(pl.col("event_type") == "favorite").then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("etype")
        )
        .drop("event_type")
        .collect()
    )
    print(f"    Loaded offline history: {off_hist.height:,} rows in {time.time()-t1:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 3. NEARLINE HOURLY CAUSAL TRENDING (last 24h strictly < req_hour_floor!)
    #    Zero leakage: for requests in hour [h, h+1h), uses only events < h!
    # ------------------------------------------------------------------
    print("  [3/5] Computing hourly causal nearline trending + offline 7d pop...", flush=True)
    t2 = time.time()
    recent_24h = (
        hist_scan.filter(
            (pl.col("event_time_offset_us") >= t_cut - 30 * US_HOUR)
            & (pl.col("event_time_offset_us") < t_cut)
        )
        .select(["item_id", "event_type", "event_time_offset_us"])
        .join(cat_active, on="item_id", how="inner")
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message").then(pl.lit(8.0, dtype=pl.Float32))
            .when(pl.col("event_type") == "favorite").then(pl.lit(2.5, dtype=pl.Float32))
            .otherwise(pl.lit(0.35, dtype=pl.Float32))
            .alias("ev_w")
        )
        .drop("event_type")
        .collect()
    )

    hour_buckets = requests_df["req_hour_floor"].unique().sort().to_list()
    nl_loc_parts, nl_reg_parts = [], []
    for h_cut in hour_buckets:
        sub_r = requests_df.filter(pl.col("req_hour_floor") == h_cut)
        sub_h = recent_24h.filter(
            (pl.col("event_time_offset_us") >= h_cut - 24 * US_HOUR)
            & (pl.col("event_time_offset_us") < h_cut)
        )
        if sub_h.height == 0:
            continue
        nl_agg = (
            sub_h.with_columns(
                (
                    pl.col("ev_w")
                    * (-((pl.lit(h_cut) - pl.col("event_time_offset_us")).cast(pl.Float64) / (6.0 * US_HOUR))).exp()
                ).cast(pl.Float32).alias("w")
            )
            .group_by(["microcat_id", "region_id", "location_id", "item_id"])
            .agg(pl.col("w").sum().alias("score_nl"))
        )
        tl = (
            nl_agg.sort(["microcat_id", "location_id", "score_nl"], descending=[False, False, True])
            .group_by(["microcat_id", "location_id"], maintain_order=True)
            .head(30)
            .select(["microcat_id", "location_id", "item_id", "score_nl"])
            .rename({"score_nl": "score_nl_loc"})
        )
        tr = (
            nl_agg.sort(["microcat_id", "region_id", "score_nl"], descending=[False, False, True])
            .group_by(["microcat_id", "region_id"], maintain_order=True)
            .head(20)
            .select(["microcat_id", "region_id", "item_id", "score_nl"])
            .rename({"score_nl": "score_nl_reg"})
        )
        nl_loc_parts.append(
            sub_r.select(["request_id", "anchor_item_id", "microcat_id", "location_id"])
            .join(tl, on=["microcat_id", "location_id"], how="inner")
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .select(["request_id", "item_id", "score_nl_loc"])
        )
        nl_reg_parts.append(
            sub_r.select(["request_id", "anchor_item_id", "microcat_id", "region_id"])
            .join(tr, on=["microcat_id", "region_id"], how="inner")
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .select(["request_id", "item_id", "score_nl_reg"])
        )

    nl_loc_df = pl.concat(nl_loc_parts, how="vertical") if nl_loc_parts else pl.DataFrame({"request_id": [], "item_id": [], "score_nl_loc": []})
    nl_reg_df = pl.concat(nl_reg_parts, how="vertical") if nl_reg_parts else pl.DataFrame({"request_id": [], "item_id": [], "score_nl_reg": []})

    # Offline 7d popularity
    off_pop = (
        off_hist.filter(pl.col("event_time_offset_us") >= t_offline_end - 7 * US_DAY)
        .with_columns(
            (
                pl.when(pl.col("etype") == 2).then(8.0)
                .when(pl.col("etype") == 1).then(2.5)
                .otherwise(0.3)
                * (-((t_offline_end - pl.col("event_time_offset_us")).cast(pl.Float64) / (2.5 * US_DAY))).exp()
            ).cast(pl.Float32).alias("pop_w")
        )
        .group_by(["microcat_id", "region_id", "location_id", "item_id"])
        .agg(pl.col("pop_w").sum().alias("score_pop"))
    )
    top_loc = (
        off_pop.sort(["microcat_id", "location_id", "score_pop"], descending=[False, False, True])
        .group_by(["microcat_id", "location_id"], maintain_order=True)
        .head(25)
        .select(["microcat_id", "location_id", "item_id", "score_pop"])
        .rename({"score_pop": "score_pop_loc"})
    )
    top_reg = (
        off_pop.sort(["microcat_id", "region_id", "score_pop"], descending=[False, False, True])
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .head(20)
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
    print(f"    Nearline (nl_loc={nl_loc_df.height:,}, nl_reg={nl_reg_df.height:,}) + Pop in {time.time()-t2:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 4. Partitioned Sparse i2i + Location-i2i + 5-min Session + u2i + u_msg_i2i
    # ------------------------------------------------------------------
    print("  [4/5] Computing partitioned i2i (cos, ses30, ses5, v2m, loc) + u2i (cos, ses5, loc, msg)...", flush=True)
    t3 = time.time()

    # User's causal recent seed items (top 20)
    user_seeds = (
        requests_df.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", "microcat_id", "region_id", "location_id"])
        .join(
            user_hist.select(["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "region_id"]),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(
            (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .group_by(["request_id", "microcat_id", "region_id", "location_id", "anchor_view_offset_us", "item_id"])
        .agg([
            pl.col("event_time_offset_us").max().alias("last_t"),
            pl.when(pl.col("event_type") == "first_text_message").then(3.5)
            .when(pl.col("event_type") == "favorite").then(2.5)
            .otherwise(1.0).max().alias("ev_w"),
            (pl.col("event_type") == "first_text_message").any().alias("is_msg_seed"),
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
        .select(["request_id", "microcat_id", "region_id", "location_id", "item_id", "seed_w", "is_msg_seed"])
    )

    off_parts = off_hist.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    req_parts = requests_df.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    seed_parts = user_seeds.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)

    # Item -> location map for fast same-location lookup inside each partition
    cat_loc_map = dict(zip(catalog["item_id"].to_numpy(), catalog["location_id"].to_numpy()))

    buckets = {
        "score_i2i_cos": ([], [], []),
        "score_i2i_ses": ([], [], []),
        "score_i2i_5m": ([], [], []),
        "score_i2i_v2m": ([], [], []),
        "score_i2i_loc": ([], [], []),
        "score_u2i_cos": ([], [], []),
        "score_u2i_5m": ([], [], []),
        "score_u2i_loc": ([], [], []),
        "score_umsg_i2i": ([], [], []),
    }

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

        # Location array for uniq_items
        uniq_item_locs = np.array([cat_loc_map.get(int(it), -1) for it in uniq_items], dtype=np.int32)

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
        u_diag = np.asarray(U_norm.power(2).sum(axis=1)).ravel().astype(np.float32)

        msg_mask = etype_arr >= 1
        has_msg = np.any(msg_mask)
        if has_msg:
            m_w = (
                np.where(etype_arr[msg_mask] == 2, 1.0, 0.3)
                * np.exp(-age_days[msg_mask] / 8.0)
                * u_iuf[user_idx[msg_mask]]
            ).astype(np.float32)
            U_msg = sparse.csr_matrix((m_w, (item_idx[msg_mask], user_idx[msg_mask])), shape=(n_items, n_users), dtype=np.float32)
            U_msg.sum_duplicates()
            m_norm = np.power(np.asarray(U_msg.power(2).sum(axis=1)).ravel() + 1e-8, 0.3) + 0.5
            U_msg_norm = sparse.diags((1.0 / m_norm).astype(np.float32)) @ U_msg

        S30_norm, s30_diag = _build_session_matrix(user_idx, time_arr, item_idx, age_days, etype_arr, n_items, SES30_GAP_US, 9.0)
        S5_norm, s5_diag = _build_session_matrix(user_idx, time_arr, item_idx, age_days, etype_arr, n_items, SES5_GAP_US, 8.0)

        req_id_arr = r_df["request_id"].to_numpy()
        anchor_arr = r_df["anchor_item_id"].to_numpy()
        req_loc_arr = r_df["location_id"].to_numpy()
        uniq_anchors, inv_anchor = np.unique(anchor_arr, return_inverse=True)

        pos = np.searchsorted(uniq_items, uniq_anchors)
        valid_mask = (pos < n_items) & (uniq_items[np.minimum(pos, n_items - 1)] == uniq_anchors)
        valid_anchor_local = pos[valid_mask]
        valid_anchor_orig_idx = np.where(valid_mask)[0]

        if len(valid_anchor_local) > 0:
            CHUNK = 4096
            a_maps = {k_name: {} for k_name in ["score_i2i_cos", "score_i2i_ses", "score_i2i_5m", "score_i2i_v2m", "score_i2i_loc"]}

            for c0 in range(0, len(valid_anchor_local), CHUNK):
                c_loc = valid_anchor_local[c0:c0 + CHUNK]
                c_orig = valid_anchor_orig_idx[c0:c0 + CHUNK]
                c_locs_geo = uniq_item_locs[c_loc]

                sim_cos = U_norm[c_loc] @ U_norm.T
                rr, cc, vv = _top_k_from_csr(sim_cos, 60)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != c_loc[r_i]:
                        a_maps["score_i2i_cos"].setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

                # Same-location i2i from sim_cos!
                rr, cc, vv = _top_k_same_loc_from_csr(sim_cos, c_locs_geo, uniq_item_locs, 50)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != c_loc[r_i]:
                        a_maps["score_i2i_loc"].setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

                sim_ses = S30_norm[c_loc] @ S30_norm.T
                rr, cc, vv = _top_k_from_csr(sim_ses, 50)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != c_loc[r_i]:
                        a_maps["score_i2i_ses"].setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

                sim_5m = S5_norm[c_loc] @ S5_norm.T
                rr, cc, vv = _top_k_from_csr(sim_5m, 50)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != c_loc[r_i]:
                        a_maps["score_i2i_5m"].setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

                if has_msg:
                    sim_v2m = U_norm[c_loc] @ U_msg_norm.T
                    rr, cc, vv = _top_k_from_csr(sim_v2m, 50)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if c_i != c_loc[r_i]:
                            a_maps["score_i2i_v2m"].setdefault(c_orig[r_i], []).append((uniq_items[c_i], v_i))

            for req_pos, orig_a in enumerate(inv_anchor):
                rid = req_id_arr[req_pos]
                for bname, amap in a_maps.items():
                    if orig_a in amap:
                        ps = amap[orig_a]
                        buckets[bname][0].extend([rid] * len(ps))
                        buckets[bname][1].extend([p[0] for p in ps])
                        buckets[bname][2].extend([p[1] for p in ps])

        # User-based u2i2i (cos, 5m-session, same-location, and messaged-items-i2i!)
        if key in seed_parts:
            sd = seed_parts[key]
            s_rids = sd["request_id"].to_numpy()
            s_items = sd["item_id"].to_numpy()
            s_ws = sd["seed_w"].to_numpy()
            s_is_msg = sd["is_msg_seed"].to_numpy()

            s_pos = np.searchsorted(uniq_items, s_items)
            s_valid = (s_pos < n_items) & (uniq_items[np.minimum(s_pos, n_items - 1)] == s_items)
            if np.any(s_valid):
                s_rids = s_rids[s_valid]
                s_loc = s_pos[s_valid]
                s_ws = s_ws[s_valid]
                s_is_msg = s_is_msg[s_valid]

                uniq_sr, sr_inv = np.unique(s_rids, return_inverse=True)
                n_sr = len(uniq_sr)
                Q = sparse.csr_matrix((s_ws, (sr_inv, s_loc)), shape=(n_sr, n_items), dtype=np.float32)
                q_sum = np.asarray(Q.sum(axis=1)).ravel() + 1e-8
                Q = sparse.diags((1.0 / q_sum).astype(np.float32)) @ Q

                rid_to_anchor = dict(zip(req_id_arr, anchor_arr))
                rid_to_loc = dict(zip(req_id_arr, req_loc_arr))
                sr_anchors = np.array([rid_to_anchor[r] for r in uniq_sr], dtype=np.int32)
                sr_locs = np.array([rid_to_loc[r] for r in uniq_sr], dtype=np.int32)

                # Separate Q_msg for previously messaged seed items
                has_msg_seeds = np.any(s_is_msg)
                if has_msg_seeds:
                    Q_msg = sparse.csr_matrix((s_ws[s_is_msg], (sr_inv[s_is_msg], s_loc[s_is_msg])), shape=(n_sr, n_items), dtype=np.float32)
                    qm_sum = np.asarray(Q_msg.sum(axis=1)).ravel() + 1e-8
                    Q_msg = sparse.diags((1.0 / qm_sum).astype(np.float32)) @ Q_msg

                CHUNK = 4096
                for c0 in range(0, n_sr, CHUNK):
                    Q_sub = Q[c0:c0 + CHUNK]
                    sub_locs = sr_locs[c0:c0 + CHUNK]

                    sim_uc = (Q_sub @ U_norm) @ U_norm.T - Q_sub.multiply(u_diag)
                    if has_msg:
                        sim_uc = sim_uc + 0.55 * ((Q_sub @ U_norm) @ U_msg_norm.T)

                    rr, cc, vv = _top_k_from_csr(sim_uc, 75)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            buckets["score_u2i_cos"][0].append(uniq_sr[c0 + r_i])
                            buckets["score_u2i_cos"][1].append(cand_it)
                            buckets["score_u2i_cos"][2].append(v_i)

                    # Same-location u2i!
                    rr, cc, vv = _top_k_same_loc_from_csr(sim_uc, sub_locs, uniq_item_locs, 60)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            buckets["score_u2i_loc"][0].append(uniq_sr[c0 + r_i])
                            buckets["score_u2i_loc"][1].append(cand_it)
                            buckets["score_u2i_loc"][2].append(v_i)

                    # 5-min tight session u2i!
                    sim_u5 = (Q_sub @ S5_norm) @ S5_norm.T - Q_sub.multiply(s5_diag)
                    rr, cc, vv = _top_k_from_csr(sim_u5, 60)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            buckets["score_u2i_5m"][0].append(uniq_sr[c0 + r_i])
                            buckets["score_u2i_5m"][1].append(cand_it)
                            buckets["score_u2i_5m"][2].append(v_i)

                    # Previously messaged items -> i2i!
                    if has_msg_seeds:
                        Qm_sub = Q_msg[c0:c0 + CHUNK]
                        if Qm_sub.nnz > 0:
                            sim_um = (Qm_sub @ U_norm) @ U_norm.T - Qm_sub.multiply(u_diag)
                            rr, cc, vv = _top_k_from_csr(sim_um, 40)
                            for r_i, c_i, v_i in zip(rr, cc, vv):
                                if v_i <= 0:
                                    continue
                                cand_it = uniq_items[c_i]
                                if cand_it != sr_anchors[c0 + r_i]:
                                    buckets["score_umsg_i2i"][0].append(uniq_sr[c0 + r_i])
                                    buckets["score_umsg_i2i"][1].append(cand_it)
                                    buckets["score_umsg_i2i"][2].append(v_i)

    print(f"    Partitioned i2i done in {time.time()-t3:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 5. Merge all 14 candidate sources + RRF + Strict Eligibility
    # ------------------------------------------------------------------
    print("  [5/5] Merging all 14 sources with RRF...", flush=True)
    all_cols = [
        "score_revisit",
        "score_i2i_cos", "score_i2i_ses", "score_i2i_5m", "score_i2i_v2m", "score_i2i_loc",
        "score_u2i_cos", "score_u2i_5m", "score_u2i_loc", "score_umsg_i2i",
        "score_nl_loc", "score_nl_reg", "score_pop_loc", "score_pop_reg",
    ]
    dfs = []
    for d in [revisit_df, nl_loc_df, nl_reg_df, pop_loc_df, pop_reg_df]:
        if d.height > 0:
            dfs.append(d.with_columns(pl.col("item_id").cast(pl.Int32)))
    for bname, (r_l, i_l, s_l) in buckets.items():
        if i_l:
            dfs.append(pl.DataFrame({
                "request_id": r_l,
                "item_id": np.array(i_l, dtype=np.int32),
                bname: np.array(s_l, dtype=np.float32),
            }))

    norm_dfs = []
    for d in dfs:
        missing = [pl.lit(0.0, dtype=pl.Float32).alias(c) for c in all_cols if c not in d.columns]
        norm_dfs.append(d.with_columns(missing).select(["request_id", "item_id"] + all_cols))

    cands = (
        pl.concat(norm_dfs, how="vertical")
        .group_by(["request_id", "item_id"])
        .agg([pl.col(c).max() for c in all_cols])
    )

    # Strict Stepik eligibility: exclude anchor_item_id and ANY item messaged in history <= t_cut
    cands = (
        cands.join(requests_df.select(["request_id", "user_id", "anchor_item_id"]), on="request_id", how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("was_msg").is_null())
        .drop(["user_id", "anchor_item_id", "was_msg"])
    )

    rrf_weights = {
        "score_revisit": 4.2,
        "score_u2i_loc": 2.8,
        "score_u2i_cos": 2.4,
        "score_u2i_5m": 2.0,
        "score_umsg_i2i": 1.6,
        "score_i2i_loc": 2.0,
        "score_i2i_cos": 1.6,
        "score_i2i_5m": 1.5,
        "score_i2i_ses": 1.2,
        "score_i2i_v2m": 1.5,
        "score_nl_loc": 0.90,
        "score_nl_reg": 0.35,
        "score_pop_loc": 0.40,
        "score_pop_reg": 0.20,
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

    cands = (
        cands.with_columns(rrf_expr.alias("stage1_rrf"))
        .sort(["request_id", "stage1_rrf"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(max_candidates)
    )
    print(f"  Total merged v3 candidates: {cands.height:,} ({cands.height/requests_df.height:.1f}/req) in {time.time()-t0:.1f}s", flush=True)
    return cands


if __name__ == "__main__":
    from metrics import evaluate_predictions

    catalog = pl.read_parquet("data/catalog.parquet")
    val_reqs = pl.read_parquet("work/slices/val_requests.parquet")
    val_tgts = pl.read_parquet("work/slices/val_targets.parquet")

    cands = generate_candidates_v3(val_reqs, t_cut=-US_DAY, catalog=catalog, max_candidates=180)
    os.makedirs("work/cands_v3", exist_ok=True)
    cands.write_parquet("work/cands_v3/val_cands.parquet")

    print("\n=== STAGE-1 v3 EVALUATION (VAL, t_cut=-1d) ===", flush=True)
    ranked = cands.with_columns(pl.col("stage1_rrf").rank("ordinal", descending=True).over("request_id").alias("rank"))
    r100 = evaluate_predictions(ranked.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=100)
    r180 = evaluate_predictions(ranked.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=180)
    print(
        f"  [COMBINED v3 RRF] NDCG@10={r100['ndcg@10']:.5f} | HR@10={r100['hitrate@10']:.5f} | "
        f"R@10={r100['recall@10']:.5f} | R@50={r100['recall@50']:.5f} | R@100={r100['recall@100']:.5f} | R@180={r180['recall@180']:.5f}",
        flush=True,
    )
    for col in ["score_revisit", "score_u2i_loc", "score_u2i_cos", "score_u2i_5m", "score_umsg_i2i", "score_i2i_loc", "score_i2i_cos", "score_i2i_5m", "score_nl_loc"]:
        sub = cands.filter(pl.col(col) > 0).with_columns(pl.col(col).rank("ordinal", descending=True).over("request_id").alias("rank"))
        r = evaluate_predictions(sub.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=100)
        print(f"  [{col:16s}] NDCG@10={r['ndcg@10']:.5f} | R@50={r['recall@50']:.5f} | R@100={r['recall@100']:.5f}", flush=True)
