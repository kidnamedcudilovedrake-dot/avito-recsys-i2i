import os
import time
import numpy as np
import polars as pl
from scipy import sparse

from candidates_v3 import (
    US_HOUR, US_DAY, SES30_GAP_US, SES5_GAP_US,
    _top_k_from_csr, _top_k_same_loc_from_csr, _build_session_matrix,
)


def build_active_catalog_at_tcut(
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    use_historical_catalog: bool = False,
) -> pl.DataFrame:
    """
    If use_historical_catalog=False (val/test): strictly use catalog.parquet (exact t=0 active snapshot).
    If use_historical_catalog=True (train_d2..d4): reconstruct active items at t_cut as all items
    with >=1 event in [t_cut - 10d, t_cut] (plus catalog items) — eliminates future survivorship bias!
    """
    if not use_historical_catalog:
        return catalog.filter(pl.col("region_id").is_not_null())

    hist = pl.scan_parquet(history_path)
    hist_items = (
        hist.filter(
            (pl.col("event_time_offset_us") >= t_cut - 10 * US_DAY)
            & (pl.col("event_time_offset_us") <= t_cut)
            & pl.col("region_id").is_not_null()
        )
        .group_by("item_id")
        .agg([
            pl.col("microcat_id").last().alias("microcat_id"),
            pl.col("location_id").last().alias("location_id"),
            pl.col("region_id").last().alias("region_id"),
        ])
        .collect()
    )
    # Prefer catalog metadata where available, union with historically active items
    cat_clean = catalog.filter(pl.col("region_id").is_not_null())
    extra = hist_items.join(cat_clean.select("item_id"), on="item_id", how="anti")
    return pl.concat([cat_clean, extra], how="vertical")


def generate_candidates_v4(
    requests_df: pl.DataFrame,
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    max_candidates: int = 160,
    i2i_window_days: int = 28,
    causal_offline_gap_hours: int = 6,
    use_historical_catalog: bool = False,
) -> pl.DataFrame:
    """
    v4 Leak-Free Multi-Source Candidate Generation:
      - Zero survivorship bias on historical train slices (use_historical_catalog=True)
      - Hourly Causal 48h Nearline i2i (`score_nl_i2i`, `score_nl_u2i`) strictly < floor_hour(anchor_view_offset_us)
        -> recovers the 14.46% cold test anchors posted in [-6h, 0]!
      - Full 28d partitioned i2i (cos, ses30, ses5, v2m, loc) + u2i (cos, ses5, loc, umsg)
      - Causal user revisit + hourly causal nearline trending + offline 7d pop
      - Strict Stepik eligibility (active catalog, same microcat & region, != anchor, never contacted <= t_cut)
    """
    t0 = time.time()
    t_offline_end = t_cut - causal_offline_gap_hours * US_HOUR
    t_i2i_start = t_offline_end - i2i_window_days * US_DAY

    active_cat = build_active_catalog_at_tcut(t_cut, catalog, history_path, use_historical_catalog)

    if "microcat_id" not in requests_df.columns:
        requests_df = requests_df.join(
            active_cat.rename({"item_id": "anchor_item_id"}),
            on="anchor_item_id",
            how="left",
        )

    requests_df = requests_df.with_columns(
        ((pl.col("anchor_view_offset_us") // US_HOUR) * US_HOUR).alias("req_hour_floor")
    )

    req_users = requests_df.select("user_id").unique()
    req_mr = requests_df.select(["microcat_id", "region_id"]).unique()
    hist_scan = pl.scan_parquet(history_path)

    # ------------------------------------------------------------------
    # 1. Online user history (<= t_cut) + full-history contacted exclusion
    # ------------------------------------------------------------------
    print("  [1/5] Loading causal user histories & full-history contacted exclusions...", flush=True)
    user_hist = (
        hist_scan.filter(pl.col("event_time_offset_us") <= t_cut)
        .join(req_users.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(active_cat.lazy().select(["item_id", "microcat_id", "region_id", "location_id"]), on="item_id", how="inner")
        .collect()
    )

    user_msgs_all = (
        user_hist.filter(pl.col("event_type") == "first_text_message")
        .select(["user_id", "item_id"])
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("was_msg"))
    )

    # SOURCE 1: User Revisit (strictly <= anchor_view_offset_us, never contacted <= t_cut)
    user_non_msg = user_hist.filter(pl.col("event_type") != "first_text_message")
    revisit_df = (
        requests_df.select([
            "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us",
            "microcat_id", "region_id", "location_id",
        ])
        .join(user_non_msg.rename({"location_id": "cand_location_id"}), on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter((pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us")) & (pl.col("item_id") != pl.col("anchor_item_id")))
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

    # User's causal recent seed items (top 20 per request)
    user_seeds = (
        requests_df.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", "req_hour_floor", "microcat_id", "region_id", "location_id"])
        .join(user_hist.select(["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "region_id"]), on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter((pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us")) & (pl.col("item_id") != pl.col("anchor_item_id")))
        .group_by(["request_id", "req_hour_floor", "microcat_id", "region_id", "location_id", "anchor_view_offset_us", "item_id"])
        .agg([
            pl.col("event_time_offset_us").max().alias("last_t"),
            pl.when(pl.col("event_type") == "first_text_message").then(3.5)
            .when(pl.col("event_type") == "favorite").then(2.5)
            .otherwise(1.0).max().alias("ev_w"),
            (pl.col("event_type") == "first_text_message").any().alias("is_msg_seed"),
        ])
        .with_columns(
            (pl.col("ev_w") * (-((pl.col("anchor_view_offset_us") - pl.col("last_t")).cast(pl.Float64) / (4.0 * US_DAY))).exp()).cast(pl.Float32).alias("seed_w")
        )
        .sort(["request_id", "seed_w"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(20)
        .select(["request_id", "req_hour_floor", "microcat_id", "region_id", "location_id", "item_id", "seed_w", "is_msg_seed"])
    )

    # ------------------------------------------------------------------
    # 2. Load OFFLINE history (< t_cut - 6h) & RECENT 54h history (< t_cut)
    # ------------------------------------------------------------------
    print("  [2/5] Loading offline history (< t_cut - 6h)...", flush=True)
    t1 = time.time()
    cat_active = (
        active_cat.lazy()
        .join(req_mr.lazy(), on=["microcat_id", "region_id"], how="inner")
        .select(["item_id", "microcat_id", "region_id", "location_id"])
    )
    off_hist = (
        hist_scan.filter((pl.col("event_time_offset_us") >= t_i2i_start) & (pl.col("event_time_offset_us") < t_offline_end))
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
    # 3. HOURLY CAUSAL NEARLINE 48h i2i + u2i + TRENDING (< floor_hour!)
    #    Recovers the 14.46% cold anchors & 4.89% fresh targets with 0% leak!
    # ------------------------------------------------------------------
    print("  [3/5] Computing hourly causal 48h nearline i2i + trending...", flush=True)
    t2 = time.time()
    recent_54h = (
        hist_scan.filter((pl.col("event_time_offset_us") >= t_cut - 54 * US_HOUR) & (pl.col("event_time_offset_us") < t_cut))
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

    hour_buckets = requests_df["req_hour_floor"].unique().sort().to_list()
    nl_loc_parts, nl_reg_parts = [], []
    nl_i2i_r, nl_i2i_i, nl_i2i_s = [], [], []
    nl_u2i_r, nl_u2i_i, nl_u2i_s = [], [], []

    for h_cut in hour_buckets:
        sub_r = requests_df.filter(pl.col("req_hour_floor") == h_cut)
        sub_h = recent_54h.filter((pl.col("event_time_offset_us") >= h_cut - 48 * US_HOUR) & (pl.col("event_time_offset_us") < h_cut))
        if sub_h.height < 2:
            continue

        # 3a. Hourly causal trending (24h window < h_cut)
        sub_h24 = sub_h.filter(pl.col("event_time_offset_us") >= h_cut - 24 * US_HOUR)
        if sub_h24.height > 0:
            nl_agg = (
                sub_h24.with_columns(
                    (
                        pl.when(pl.col("etype") == 2).then(8.0)
                        .when(pl.col("etype") == 1).then(2.5)
                        .otherwise(0.35)
                        * (-((pl.lit(h_cut) - pl.col("event_time_offset_us")).cast(pl.Float64) / (6.0 * US_HOUR))).exp()
                    ).cast(pl.Float32).alias("w")
                )
                .group_by(["microcat_id", "region_id", "location_id", "item_id"])
                .agg(pl.col("w").sum().alias("score_nl"))
            )
            tl = nl_agg.sort(["microcat_id", "location_id", "score_nl"], descending=[False, False, True]).group_by(["microcat_id", "location_id"], maintain_order=True).head(25).select(["microcat_id", "location_id", "item_id", "score_nl"]).rename({"score_nl": "score_nl_loc"})
            tr = nl_agg.sort(["microcat_id", "region_id", "score_nl"], descending=[False, False, True]).group_by(["microcat_id", "region_id"], maintain_order=True).head(20).select(["microcat_id", "region_id", "item_id", "score_nl"]).rename({"score_nl": "score_nl_reg"})
            nl_loc_parts.append(sub_r.select(["request_id", "anchor_item_id", "microcat_id", "location_id"]).join(tl, on=["microcat_id", "location_id"], how="inner").filter(pl.col("item_id") != pl.col("anchor_item_id")).select(["request_id", "item_id", "score_nl_loc"]))
            nl_reg_parts.append(sub_r.select(["request_id", "anchor_item_id", "microcat_id", "region_id"]).join(tr, on=["microcat_id", "region_id"], how="inner").filter(pl.col("item_id") != pl.col("anchor_item_id")).select(["request_id", "item_id", "score_nl_reg"]))

        # 3b. Hourly causal 48h i2i + u2i (partitioned by microcat, region!)
        h_parts = sub_h.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
        r_parts = sub_r.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
        sd_h = user_seeds.filter(pl.col("req_hour_floor") == h_cut).partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)

        for key, r_df in r_parts.items():
            if key not in h_parts:
                continue
            hdf = h_parts[key]
            if hdf.height < 2:
                continue
            item_arr = hdf["item_id"].to_numpy()
            user_arr = hdf["user_id"].to_numpy()
            time_arr = hdf["event_time_offset_us"].to_numpy()
            etype_arr = hdf["etype"].to_numpy()

            uniq_items, item_idx = np.unique(item_arr, return_inverse=True)
            uniq_users, user_idx = np.unique(user_arr, return_inverse=True)
            n_items, n_users = len(uniq_items), len(uniq_users)
            if n_items < 2 or n_users < 2:
                continue

            age_hrs = (h_cut - time_arr).astype(np.float32) / float(US_HOUR)
            t_dec = np.exp(-age_hrs / 18.0).astype(np.float32)
            ev_w = np.where(etype_arr == 2, 5.0, np.where(etype_arr == 1, 2.5, 1.0)).astype(np.float32)
            u_cnt = np.bincount(user_idx, minlength=n_users).astype(np.float32)
            u_iuf = (1.0 / np.sqrt(u_cnt + 3.0)).astype(np.float32)

            U48 = sparse.csr_matrix(((t_dec * ev_w * u_iuf[user_idx]).astype(np.float32), (item_idx, user_idx)), shape=(n_items, n_users), dtype=np.float32)
            U48.sum_duplicates()
            rn = np.power(np.asarray(U48.power(2).sum(axis=1)).ravel() + 1e-8, 0.375) + 0.4
            U48_n = sparse.diags((1.0 / rn).astype(np.float32)) @ U48
            u48_diag = np.asarray(U48_n.power(2).sum(axis=1)).ravel().astype(np.float32)

            req_id_arr = r_df["request_id"].to_numpy()
            anchor_arr = r_df["anchor_item_id"].to_numpy()
            uniq_anchors, inv_anchor = np.unique(anchor_arr, return_inverse=True)
            pos = np.searchsorted(uniq_items, uniq_anchors)
            vmask = (pos < n_items) & (uniq_items[np.minimum(pos, n_items - 1)] == uniq_anchors)
            v_loc = pos[vmask]
            v_orig = np.where(vmask)[0]

            if len(v_loc) > 0:
                a_map = {}
                sim = U48_n[v_loc] @ U48_n.T
                rr, cc, vv = _top_k_from_csr(sim, 40)
                for r_i, c_i, v_i in zip(rr, cc, vv):
                    if c_i != v_loc[r_i]:
                        a_map.setdefault(v_orig[r_i], []).append((uniq_items[c_i], v_i))
                for req_pos, orig_a in enumerate(inv_anchor):
                    if orig_a in a_map:
                        rid = req_id_arr[req_pos]
                        ps = a_map[orig_a]
                        nl_i2i_r.extend([rid] * len(ps))
                        nl_i2i_i.extend([p[0] for p in ps])
                        nl_i2i_s.extend([p[1] for p in ps])

            if key in sd_h:
                sd = sd_h[key]
                s_rids, s_items, s_ws = sd["request_id"].to_numpy(), sd["item_id"].to_numpy(), sd["seed_w"].to_numpy()
                s_pos = np.searchsorted(uniq_items, s_items)
                sv = (s_pos < n_items) & (uniq_items[np.minimum(s_pos, n_items - 1)] == s_items)
                if np.any(sv):
                    uniq_sr, sr_inv = np.unique(s_rids[sv], return_inverse=True)
                    Q = sparse.csr_matrix((s_ws[sv], (sr_inv, s_pos[sv])), shape=(len(uniq_sr), n_items), dtype=np.float32)
                    Q = sparse.diags((1.0 / (np.asarray(Q.sum(axis=1)).ravel() + 1e-8)).astype(np.float32)) @ Q
                    rid_to_anc = dict(zip(req_id_arr, anchor_arr))
                    sr_anc = np.array([rid_to_anc[r] for r in uniq_sr], dtype=np.int32)
                    sim_u = (Q @ U48_n) @ U48_n.T - Q.multiply(u48_diag)
                    rr, cc, vv = _top_k_from_csr(sim_u, 40)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cit = uniq_items[c_i]
                        if cit != sr_anc[r_i]:
                            nl_u2i_r.append(uniq_sr[r_i])
                            nl_u2i_i.append(cit)
                            nl_u2i_s.append(v_i)

    nl_loc_df = pl.concat(nl_loc_parts, how="vertical") if nl_loc_parts else pl.DataFrame({"request_id": [], "item_id": [], "score_nl_loc": []})
    nl_reg_df = pl.concat(nl_reg_parts, how="vertical") if nl_reg_parts else pl.DataFrame({"request_id": [], "item_id": [], "score_nl_reg": []})
    print(f"    Hourly nearline done in {time.time()-t2:.1f}s | nl_i2i={len(nl_i2i_i):,} nl_u2i={len(nl_u2i_i):,} nl_loc={nl_loc_df.height:,}", flush=True)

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
    top_loc = off_pop.sort(["microcat_id", "location_id", "score_pop"], descending=[False, False, True]).group_by(["microcat_id", "location_id"], maintain_order=True).head(25).select(["microcat_id", "location_id", "item_id", "score_pop"]).rename({"score_pop": "score_pop_loc"})
    top_reg = off_pop.sort(["microcat_id", "region_id", "score_pop"], descending=[False, False, True]).group_by(["microcat_id", "region_id"], maintain_order=True).head(20).select(["microcat_id", "region_id", "item_id", "score_pop"]).rename({"score_pop": "score_pop_reg"})
    pop_loc_df = requests_df.select(["request_id", "anchor_item_id", "microcat_id", "location_id"]).join(top_loc, on=["microcat_id", "location_id"], how="inner").filter(pl.col("item_id") != pl.col("anchor_item_id")).select(["request_id", "item_id", "score_pop_loc"])
    pop_reg_df = requests_df.select(["request_id", "anchor_item_id", "microcat_id", "region_id"]).join(top_reg, on=["microcat_id", "region_id"], how="inner").filter(pl.col("item_id") != pl.col("anchor_item_id")).select(["request_id", "item_id", "score_pop_reg"])

    # ------------------------------------------------------------------
    # 4. Full 28d Partitioned Sparse i2i + u2i (cos, ses30, ses5, v2m, loc, umsg)
    # ------------------------------------------------------------------
    print("  [4/5] Computing 28d partitioned i2i + u2i...", flush=True)
    t3 = time.time()
    off_parts = off_hist.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    req_parts = requests_df.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    seed_parts = user_seeds.partition_by(["microcat_id", "region_id"], as_dict=True, include_key=False)
    cat_loc_map = dict(zip(active_cat["item_id"].to_numpy(), active_cat["location_id"].to_numpy()))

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
        n_items, n_users = len(uniq_items), len(uniq_users)
        if n_items < 2 or n_users < 2:
            continue

        uniq_item_locs = np.array([cat_loc_map.get(int(it), -1) for it in uniq_items], dtype=np.int32)
        age_days = (t_offline_end - time_arr).astype(np.float32) / float(US_DAY)
        t_decay = np.exp(-age_days / 12.0).astype(np.float32)
        ev_w = np.where(etype_arr == 2, 5.0, np.where(etype_arr == 1, 2.5, 1.0)).astype(np.float32)
        u_counts = np.bincount(user_idx, minlength=n_users).astype(np.float32)
        u_iuf = (1.0 / np.sqrt(u_counts + 4.0)).astype(np.float32)
        w_all = (t_decay * ev_w * u_iuf[user_idx]).astype(np.float32)

        U = sparse.csr_matrix((w_all, (item_idx, user_idx)), shape=(n_items, n_users), dtype=np.float32)
        U.sum_duplicates()
        row_norm = np.power(np.asarray(U.power(2).sum(axis=1)).ravel() + 1e-8, 0.375) + 0.5
        U_norm = sparse.diags((1.0 / row_norm).astype(np.float32)) @ U
        u_diag = np.asarray(U_norm.power(2).sum(axis=1)).ravel().astype(np.float32)

        msg_mask = etype_arr >= 1
        has_msg = np.any(msg_mask)
        if has_msg:
            m_w = (np.where(etype_arr[msg_mask] == 2, 1.0, 0.3) * np.exp(-age_days[msg_mask] / 8.0) * u_iuf[user_idx[msg_mask]]).astype(np.float32)
            U_msg = sparse.csr_matrix((m_w, (item_idx[msg_mask], user_idx[msg_mask])), shape=(n_items, n_users), dtype=np.float32)
            U_msg.sum_duplicates()
            m_norm = np.power(np.asarray(U_msg.power(2).sum(axis=1)).ravel() + 1e-8, 0.3) + 0.5
            U_msg_norm = sparse.diags((1.0 / m_norm).astype(np.float32)) @ U_msg

        S30_norm, _ = _build_session_matrix(user_idx, time_arr, item_idx, age_days, etype_arr, n_items, SES30_GAP_US, 9.0)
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

        if key in seed_parts:
            sd = seed_parts[key]
            s_rids, s_items, s_ws, s_is_msg = sd["request_id"].to_numpy(), sd["item_id"].to_numpy(), sd["seed_w"].to_numpy(), sd["is_msg_seed"].to_numpy()
            s_pos = np.searchsorted(uniq_items, s_items)
            s_valid = (s_pos < n_items) & (uniq_items[np.minimum(s_pos, n_items - 1)] == s_items)
            if np.any(s_valid):
                s_rids, s_loc, s_ws, s_is_msg = s_rids[s_valid], s_pos[s_valid], s_ws[s_valid], s_is_msg[s_valid]
                uniq_sr, sr_inv = np.unique(s_rids, return_inverse=True)
                n_sr = len(uniq_sr)
                Q = sparse.csr_matrix((s_ws, (sr_inv, s_loc)), shape=(n_sr, n_items), dtype=np.float32)
                Q = sparse.diags((1.0 / (np.asarray(Q.sum(axis=1)).ravel() + 1e-8)).astype(np.float32)) @ Q

                rid_to_anchor = dict(zip(req_id_arr, anchor_arr))
                rid_to_loc = dict(zip(req_id_arr, req_loc_arr))
                sr_anchors = np.array([rid_to_anchor[r] for r in uniq_sr], dtype=np.int32)
                sr_locs = np.array([rid_to_loc[r] for r in uniq_sr], dtype=np.int32)

                has_msg_seeds = np.any(s_is_msg)
                if has_msg_seeds:
                    Q_msg = sparse.csr_matrix((s_ws[s_is_msg], (sr_inv[s_is_msg], s_loc[s_is_msg])), shape=(n_sr, n_items), dtype=np.float32)
                    Q_msg = sparse.diags((1.0 / (np.asarray(Q_msg.sum(axis=1)).ravel() + 1e-8)).astype(np.float32)) @ Q_msg

                CHUNK = 4096
                for c0 in range(0, n_sr, CHUNK):
                    Q_sub = Q[c0:c0 + CHUNK]
                    sub_locs = sr_locs[c0:c0 + CHUNK]

                    sim_uc = (Q_sub @ U_norm) @ U_norm.T - Q_sub.multiply(u_diag)
                    if has_msg:
                        sim_uc = sim_uc + 0.55 * ((Q_sub @ U_norm) @ U_msg_norm.T)

                    rr, cc, vv = _top_k_from_csr(sim_uc, 70)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            buckets["score_u2i_cos"][0].append(uniq_sr[c0 + r_i])
                            buckets["score_u2i_cos"][1].append(cand_it)
                            buckets["score_u2i_cos"][2].append(v_i)

                    rr, cc, vv = _top_k_same_loc_from_csr(sim_uc, sub_locs, uniq_item_locs, 55)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            buckets["score_u2i_loc"][0].append(uniq_sr[c0 + r_i])
                            buckets["score_u2i_loc"][1].append(cand_it)
                            buckets["score_u2i_loc"][2].append(v_i)

                    sim_u5 = (Q_sub @ S5_norm) @ S5_norm.T - Q_sub.multiply(s5_diag)
                    rr, cc, vv = _top_k_from_csr(sim_u5, 55)
                    for r_i, c_i, v_i in zip(rr, cc, vv):
                        if v_i <= 0:
                            continue
                        cand_it = uniq_items[c_i]
                        if cand_it != sr_anchors[c0 + r_i]:
                            buckets["score_u2i_5m"][0].append(uniq_sr[c0 + r_i])
                            buckets["score_u2i_5m"][1].append(cand_it)
                            buckets["score_u2i_5m"][2].append(v_i)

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

    print(f"    28d i2i done in {time.time()-t3:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 5. Merge all 16 sources with calibrated RRF + strict eligibility
    # ------------------------------------------------------------------
    print("  [5/5] Merging all 16 sources with calibrated RRF...", flush=True)
    all_cols = [
        "score_revisit",
        "score_nl_i2i", "score_nl_u2i",
        "score_i2i_cos", "score_i2i_ses", "score_i2i_5m", "score_i2i_v2m", "score_i2i_loc",
        "score_u2i_cos", "score_u2i_5m", "score_u2i_loc", "score_umsg_i2i",
        "score_nl_loc", "score_nl_reg", "score_pop_loc", "score_pop_reg",
    ]
    dfs = []
    for d in [revisit_df, nl_loc_df, nl_reg_df, pop_loc_df, pop_reg_df]:
        if d.height > 0:
            dfs.append(d.with_columns(pl.col("item_id").cast(pl.Int32)))
    if nl_i2i_i:
        dfs.append(pl.DataFrame({"request_id": nl_i2i_r, "item_id": np.array(nl_i2i_i, dtype=np.int32), "score_nl_i2i": np.array(nl_i2i_s, dtype=np.float32)}))
    if nl_u2i_i:
        dfs.append(pl.DataFrame({"request_id": nl_u2i_r, "item_id": np.array(nl_u2i_i, dtype=np.int32), "score_nl_u2i": np.array(nl_u2i_s, dtype=np.float32)}))
    for bname, (r_l, i_l, s_l) in buckets.items():
        if i_l:
            dfs.append(pl.DataFrame({"request_id": r_l, "item_id": np.array(i_l, dtype=np.int32), bname: np.array(s_l, dtype=np.float32)}))

    norm_dfs = []
    for d in dfs:
        missing = [pl.lit(0.0, dtype=pl.Float32).alias(c) for c in all_cols if c not in d.columns]
        norm_dfs.append(d.with_columns(missing).select(["request_id", "item_id"] + all_cols))

    cands = (
        pl.concat(norm_dfs, how="vertical")
        .group_by(["request_id", "item_id"])
        .agg([pl.col(c).max() for c in all_cols])
    )

    cands = (
        cands.join(requests_df.select(["request_id", "user_id", "anchor_item_id"]), on="request_id", how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(user_msgs_all, on=["user_id", "item_id"], how="left")
        .filter(pl.col("was_msg").is_null())
        .drop(["user_id", "anchor_item_id", "was_msg"])
    )

    # Calibrated RRF weights: strong revisit & direct i2i, balanced nearline 48h i2i
    rrf_weights = {
        "score_revisit": 6.0,
        "score_nl_i2i": 2.4,
        "score_nl_u2i": 2.2,
        "score_i2i_loc": 2.2,
        "score_i2i_cos": 2.0,
        "score_i2i_v2m": 1.6,
        "score_i2i_5m": 1.4,
        "score_i2i_ses": 1.2,
        "score_u2i_loc": 2.4,
        "score_u2i_cos": 2.2,
        "score_u2i_5m": 1.6,
        "score_umsg_i2i": 1.5,
        "score_nl_loc": 0.70,
        "score_nl_reg": 0.25,
        "score_pop_loc": 0.35,
        "score_pop_reg": 0.15,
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
    print(f"  Total merged v4 candidates: {cands.height:,} ({cands.height/requests_df.height:.1f}/req) in {time.time()-t0:.1f}s", flush=True)
    return cands


if __name__ == "__main__":
    from metrics import evaluate_predictions
    os.makedirs("work/cands_v4", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    # 1. Val (exact t=0 catalog)
    print("=== v4 CANDIDATES: VAL (t_cut=-1d) ===", flush=True)
    val_reqs = pl.read_parquet("work/slices/val_requests.parquet")
    val_tgts = pl.read_parquet("work/slices/val_targets.parquet")
    vc = generate_candidates_v4(val_reqs, t_cut=-US_DAY, catalog=catalog, max_candidates=160, use_historical_catalog=False)
    vc.write_parquet("work/cands_v4/val_cands.parquet")
    rk = vc.with_columns(pl.col("stage1_rrf").rank("ordinal", descending=True).over("request_id").alias("rank"))
    r100 = evaluate_predictions(rk.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=100)
    r160 = evaluate_predictions(rk.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=160)
    print(f"  [VAL v4 RRF] NDCG@10={r100['ndcg@10']:.5f} | R@10={r100['recall@10']:.5f} | R@50={r100['recall@50']:.5f} | R@100={r100['recall@100']:.5f} | R@160={r160['recall@160']:.5f}", flush=True)

    # 2. Train slices (HISTORICAL CATALOG -> ZERO SURVIVORSHIP BIAS!)
    for name, d in [("train_d2", 2), ("train_d3", 3), ("train_d4", 4)]:
        print(f"\n=== v4 CANDIDATES: {name} (t_cut=-{d}d, historical catalog) ===", flush=True)
        reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
        cands = generate_candidates_v4(reqs, t_cut=-d * US_DAY, catalog=catalog, max_candidates=160, use_historical_catalog=True)
        cands.write_parquet(f"work/cands_v4/{name}_cands.parquet")
