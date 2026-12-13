import time
import numpy as np
import polars as pl
from features import compute_item_stats_offline, US_HOUR, US_DAY, CAT_FEATURES

FEATURE_EXCLUDE = {"request_id", "item_id", "label"}


def compute_nearline_hourly_item_stats(
    t_cut: int,
    hour_buckets: list[int],
    target_items: pl.DataFrame,
    history_path: str = "data/history.parquet",
) -> pl.DataFrame:
    """
    Causal hourly nearline item stats:
    For each hour bucket `h_cut` in `hour_buckets`, aggregates events strictly in
    `[h_cut - 6h, h_cut)` (zero leakage into requests in `[h_cut, h_cut + 1h)`!).
    Returns DataFrame keyed by ['req_hour_floor', 'item_id'].
    """
    hist = pl.scan_parquet(history_path)
    min_h = min(hour_buckets)
    max_h = max(hour_buckets)

    recent = (
        hist.filter(
            (pl.col("event_time_offset_us") >= min_h - 6 * US_HOUR)
            & (pl.col("event_time_offset_us") < max_h)
        )
        .join(target_items.lazy(), on="item_id", how="inner")
        .select(["item_id", "event_type", "event_time_offset_us"])
        .collect()
    )

    parts = []
    for h_cut in hour_buckets:
        sub = recent.filter(
            (pl.col("event_time_offset_us") >= h_cut - 6 * US_HOUR)
            & (pl.col("event_time_offset_us") < h_cut)
        )
        if sub.height == 0:
            continue
        agg = (
            sub.with_columns([
                (pl.col("event_type") == "view").cast(pl.Int16).alias("is_v"),
                (pl.col("event_type") == "favorite").cast(pl.Int16).alias("is_f"),
                (pl.col("event_type") == "first_text_message").cast(pl.Int16).alias("is_m"),
                (pl.col("event_time_offset_us") >= h_cut - US_HOUR).alias("in_1h"),
            ])
            .group_by("item_id")
            .agg([
                pl.col("is_v").sum().cast(pl.Int16).alias("nl_views_6h"),
                pl.col("is_f").sum().cast(pl.Int16).alias("nl_favs_6h"),
                pl.col("is_m").sum().cast(pl.Int16).alias("nl_msgs_6h"),
                pl.col("is_v").filter(pl.col("in_1h")).sum().cast(pl.Int16).alias("nl_views_1h"),
                pl.col("is_m").filter(pl.col("in_1h")).sum().cast(pl.Int16).alias("nl_msgs_1h"),
                pl.col("event_time_offset_us").max().alias("nl_last_t"),
            ])
            .with_columns([
                pl.lit(h_cut, dtype=pl.Int64).alias("req_hour_floor"),
                ((pl.lit(h_cut) - pl.col("nl_last_t")).cast(pl.Float32) / (60.0 * 1e6)).alias("nl_recency_min"),
            ])
            .drop("nl_last_t")
        )
        parts.append(agg)

    if not parts:
        return pl.DataFrame({
            "req_hour_floor": pl.Series([], dtype=pl.Int64),
            "item_id": pl.Series([], dtype=pl.Int32),
            "nl_views_6h": pl.Series([], dtype=pl.Int16),
            "nl_favs_6h": pl.Series([], dtype=pl.Int16),
            "nl_msgs_6h": pl.Series([], dtype=pl.Int16),
            "nl_views_1h": pl.Series([], dtype=pl.Int16),
            "nl_msgs_1h": pl.Series([], dtype=pl.Int16),
            "nl_recency_min": pl.Series([], dtype=pl.Float32),
        })
    return pl.concat(parts, how="vertical")


def build_features_v3(
    cands_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    causal_offline_gap_hours: int = 6,
) -> pl.DataFrame:
    """Build ~135 strictly leak-free features including hourly causal nearline freshness & deep revisit."""
    t0 = time.time()
    t_offline_end = t_cut - causal_offline_gap_hours * US_HOUR

    if "microcat_id" not in requests_df.columns:
        requests_df = requests_df.join(
            catalog.rename({"item_id": "anchor_item_id"}),
            on="anchor_item_id",
            how="left",
        )
    if "req_hour_floor" not in requests_df.columns:
        requests_df = requests_df.with_columns(
            ((pl.col("anchor_view_offset_us") // US_HOUR) * US_HOUR).alias("req_hour_floor")
        )

    # 1. Offline item stats (< t_cut - 6h)
    all_items = pl.concat([
        cands_df.select("item_id"),
        requests_df.select(pl.col("anchor_item_id").alias("item_id")),
    ]).unique()

    item_stats = compute_item_stats_offline(t_offline_end, all_items, history_path)
    cand_item_stats = item_stats.rename({c: f"c_{c}" for c in item_stats.columns if c != "item_id"})
    anc_cols = ["item_id", "views_7d", "views_28d", "msgs_28d", "msg_rate_28d", "age_days", "recency_hours"]
    anc_item_stats = item_stats.select(anc_cols).rename({c: f"a_{c}" for c in anc_cols if c != "item_id"})

    # 2. Causal hourly nearline item stats (< req_hour_floor)
    hour_buckets = requests_df["req_hour_floor"].unique().sort().to_list()
    nl_stats = compute_nearline_hourly_item_stats(t_cut, hour_buckets, cands_df.select("item_id").unique(), history_path)

    # 3. Causal online user history (<= t_cut, filtered <= anchor_view_offset_us)
    req_users = requests_df.select("user_id").unique()
    hist_scan = pl.scan_parquet(history_path)
    user_hist = (
        hist_scan.filter(pl.col("event_time_offset_us") <= t_cut)
        .join(req_users.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "region_id", "location_id"])
        .collect()
    )

    # 3a. Deep User-Candidate causal features (<= anchor_view_offset_us)
    cand_ui = (
        cands_df.select(["request_id", "item_id"])
        .join(requests_df.select(["request_id", "user_id", "anchor_view_offset_us"]), on="request_id", how="inner")
    )
    uc_feats = (
        cand_ui.join(
            user_hist.select(["user_id", "item_id", "event_type", "event_time_offset_us"]),
            on=["user_id", "item_id"],
            how="inner",
        )
        .filter(pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        .with_columns((pl.col("event_time_offset_us") // US_DAY).alias("ev_day"))
        .group_by(["request_id", "item_id", "anchor_view_offset_us"])
        .agg([
            (pl.col("event_type") == "view").sum().cast(pl.Int16).alias("uc_views"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Int16).alias("uc_favs"),
            pl.col("ev_day").n_unique().cast(pl.Int16).alias("uc_n_days"),
            pl.col("event_time_offset_us").max().alias("uc_last_t"),
            pl.col("event_time_offset_us").min().alias("uc_first_t"),
            pl.col("event_time_offset_us").filter(pl.col("event_type") == "favorite").max().alias("uc_last_fav_t"),
            pl.col("event_time_offset_us").filter(pl.col("event_type") == "view").max().alias("uc_last_view_t"),
        ])
        .with_columns([
            (pl.col("uc_favs") > 0).cast(pl.Int8).alias("uc_is_fav"),
            (pl.col("uc_last_view_t") > pl.col("uc_last_fav_t")).fill_null(False).cast(pl.Int8).alias("uc_viewed_after_fav"),
            ((pl.col("anchor_view_offset_us") - pl.col("uc_last_t")).cast(pl.Float32) / 1e6).alias("uc_recency_sec"),
            ((pl.col("anchor_view_offset_us") - pl.col("uc_first_t")).cast(pl.Float32) / 1e6).alias("uc_first_age_sec"),
            ((pl.col("anchor_view_offset_us") - pl.col("uc_last_fav_t")).cast(pl.Float32) / 1e6).fill_null(-1.0).alias("uc_fav_recency_sec"),
        ])
        .with_columns([
            (pl.col("uc_recency_sec").clip(lower_bound=0.0) + 1.0).log().alias("uc_log_recency"),
            (pl.col("uc_first_age_sec").clip(lower_bound=0.0) + 1.0).log().alias("uc_log_first_age"),
            pl.when(pl.col("uc_fav_recency_sec") >= 0)
            .then((pl.col("uc_fav_recency_sec") + 1.0).log())
            .otherwise(pl.lit(-1.0, dtype=pl.Float32))
            .alias("uc_log_fav_recency"),
        ])
        .drop(["anchor_view_offset_us", "uc_last_t", "uc_first_t", "uc_last_fav_t", "uc_last_view_t"])
    )

    # 3b. User context (<= anchor_view_offset_us)
    req_u_time = requests_df.select(["request_id", "user_id", "anchor_view_offset_us", "microcat_id", "region_id"])
    u_ctx = (
        req_u_time.join(
            user_hist.select(["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "region_id"]),
            on="user_id",
            how="inner",
            suffix="_h",
        )
        .filter(pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        .with_columns([
            ((pl.col("microcat_id") == pl.col("microcat_id_h")) & (pl.col("region_id") == pl.col("region_id_h"))).alias("same_mr"),
            ((pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us")) <= 6 * US_HOUR).alias("in_6h"),
        ])
        .group_by("request_id")
        .agg([
            pl.len().cast(pl.Int32).alias("u_tot_ev"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Int32).alias("u_tot_favs"),
            (pl.col("event_type") == "first_text_message").sum().cast(pl.Int32).alias("u_tot_msgs"),
            pl.col("same_mr").sum().cast(pl.Int32).alias("u_mr_ev"),
            pl.col("item_id").filter(pl.col("same_mr")).n_unique().cast(pl.Int32).alias("u_mr_uniq_items"),
            ((pl.col("event_type") == "favorite") & pl.col("same_mr")).sum().cast(pl.Int32).alias("u_mr_favs"),
            ((pl.col("event_type") == "first_text_message") & pl.col("same_mr")).sum().cast(pl.Int32).alias("u_mr_msgs"),
            pl.col("in_6h").sum().cast(pl.Int32).alias("u_ev_6h"),
        ])
        .with_columns(
            ((pl.col("u_tot_msgs").cast(pl.Float32) + 0.1) / (pl.col("u_tot_ev").cast(pl.Float32) + 5.0)).alias("u_msg_rate")
        )
    )

    u_loc_aff = (
        req_u_time.select(["request_id", "user_id", "anchor_view_offset_us", "microcat_id"])
        .join(
            user_hist.select(["user_id", "microcat_id", "location_id", "event_type", "event_time_offset_us"]),
            on=["user_id", "microcat_id"],
            how="inner",
        )
        .filter(pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        .group_by(["request_id", "location_id"])
        .agg([
            pl.len().cast(pl.Int32).alias("u_loc_cnt"),
            (pl.col("event_type") == "first_text_message").sum().cast(pl.Int16).alias("u_loc_msgs"),
        ])
        .rename({"location_id": "cand_location_id"})
    )

    # 4. Assemble full feature matrix
    df = (
        cands_df
        .join(
            requests_df.select([
                "request_id", "anchor_item_id", "anchor_view_offset_us", "req_hour_floor",
                "microcat_id", "region_id", "location_id",
            ]).rename({"location_id": "anchor_location_id"}),
            on="request_id",
            how="inner",
        )
        .join(
            catalog.select(["item_id", "location_id"]).rename({"location_id": "cand_location_id"}),
            on="item_id",
            how="left",
        )
        .join(uc_feats, on=["request_id", "item_id"], how="left")
        .join(u_ctx, on="request_id", how="left")
        .join(u_loc_aff, on=["request_id", "cand_location_id"], how="left")
        .join(cand_item_stats, on="item_id", how="left")
        .join(anc_item_stats, left_on="anchor_item_id", right_on="item_id", how="left")
        .join(nl_stats, on=["req_hour_floor", "item_id"], how="left")
    )

    score_cols = [
        "score_revisit",
        "score_i2i_cos", "score_i2i_ses", "score_i2i_5m", "score_i2i_v2m", "score_i2i_loc",
        "score_u2i_cos", "score_u2i_5m", "score_u2i_loc", "score_umsg_i2i",
        "score_nl_loc", "score_nl_reg", "score_pop_loc", "score_pop_reg",
    ]
    df = df.with_columns([
        (pl.col("cand_location_id") == pl.col("anchor_location_id")).cast(pl.Int8).alias("same_location"),
        ((pl.col("anchor_view_offset_us") // US_HOUR) % 24).cast(pl.Int8).alias("anchor_hour"),
        pl.sum_horizontal([(pl.col(c) > 0).cast(pl.Int8) for c in score_cols]).alias("n_sources_hit"),
        pl.col("uc_views").fill_null(0),
        pl.col("uc_favs").fill_null(0),
        pl.col("uc_n_days").fill_null(0),
        pl.col("uc_is_fav").fill_null(0),
        pl.col("uc_viewed_after_fav").fill_null(0),
        pl.col("uc_recency_sec").fill_null(-1.0),
        pl.col("uc_first_age_sec").fill_null(-1.0),
        pl.col("uc_fav_recency_sec").fill_null(-1.0),
        pl.col("uc_log_recency").fill_null(-1.0),
        pl.col("uc_log_first_age").fill_null(-1.0),
        pl.col("uc_log_fav_recency").fill_null(-1.0),
        pl.col("u_loc_cnt").fill_null(0),
        pl.col("u_loc_msgs").fill_null(0),
        pl.col("u_tot_ev").fill_null(0),
        pl.col("u_tot_favs").fill_null(0),
        pl.col("u_tot_msgs").fill_null(0),
        pl.col("u_mr_ev").fill_null(0),
        pl.col("u_mr_uniq_items").fill_null(0),
        pl.col("u_mr_favs").fill_null(0),
        pl.col("u_mr_msgs").fill_null(0),
        pl.col("u_ev_6h").fill_null(0),
        pl.col("u_msg_rate").fill_null(0.02),
        pl.col("nl_views_6h").fill_null(0),
        pl.col("nl_favs_6h").fill_null(0),
        pl.col("nl_msgs_6h").fill_null(0),
        pl.col("nl_views_1h").fill_null(0),
        pl.col("nl_msgs_1h").fill_null(0),
        pl.col("nl_recency_min").fill_null(999.0),
        pl.col("c_views_1d").fill_null(0),
        pl.col("c_views_3d").fill_null(0),
        pl.col("c_views_7d").fill_null(0),
        pl.col("c_views_28d").fill_null(0),
        pl.col("c_favs_1d").fill_null(0),
        pl.col("c_favs_3d").fill_null(0),
        pl.col("c_favs_7d").fill_null(0),
        pl.col("c_favs_28d").fill_null(0),
        pl.col("c_msgs_1d").fill_null(0),
        pl.col("c_msgs_3d").fill_null(0),
        pl.col("c_msgs_7d").fill_null(0),
        pl.col("c_msgs_28d").fill_null(0),
        pl.col("c_uniq_u_7d").fill_null(0),
        pl.col("c_uniq_u_28d").fill_null(0),
        pl.col("c_msg_rate_3d").fill_null(0.02),
        pl.col("c_msg_rate_7d").fill_null(0.02),
        pl.col("c_msg_rate_28d").fill_null(0.02),
        pl.col("c_fav_rate_28d").fill_null(0.05),
        pl.col("c_msg_per_fav_28d").fill_null(0.05),
        pl.col("c_views_per_user_28d").fill_null(1.0),
        pl.col("c_age_days").fill_null(999.0),
        pl.col("c_recency_hours").fill_null(999.0),
        pl.col("c_active_span_days").fill_null(0.0),
        pl.col("c_last_msg_hours").fill_null(999.0),
        pl.col("c_last_fav_hours").fill_null(999.0),
        pl.col("c_view_trend").fill_null(1.0),
        pl.col("c_fav_trend").fill_null(1.0),
        pl.col("c_msg_trend").fill_null(1.0),
        pl.col("a_views_7d").fill_null(0),
        pl.col("a_views_28d").fill_null(0),
        pl.col("a_msgs_28d").fill_null(0),
        pl.col("a_msg_rate_28d").fill_null(0.02),
        pl.col("a_age_days").fill_null(999.0),
        pl.col("a_recency_hours").fill_null(999.0),
    ])

    # Derived interaction, nearline velocity, z-score & within-request relative rank features
    df = df.with_columns([
        ((pl.col("c_views_28d") == 0) & (pl.col("nl_views_6h") > 0)).cast(pl.Int8).alias("nl_is_brand_new"),
        ((pl.col("nl_msgs_6h").cast(pl.Float32) + 0.05) / (pl.col("nl_views_6h").cast(pl.Float32) + 3.0)).alias("nl_msg_rate_6h"),
        (pl.col("nl_views_6h").cast(pl.Float32) / (pl.col("c_views_1d").cast(pl.Float32) / 4.0 + 1.0)).alias("nl_view_spike"),
        (pl.col("u_loc_cnt").cast(pl.Float32) / (pl.col("u_mr_ev").cast(pl.Float32) + 1.0)).alias("u_loc_share"),
        (pl.col("uc_views").cast(pl.Float32) / (pl.col("u_mr_ev").cast(pl.Float32) + 1.0)).alias("uc_view_share"),
        ((pl.col("c_views_28d").cast(pl.Float32) + 1.0) / (pl.col("a_views_28d").cast(pl.Float32) + 1.0)).alias("ratio_ca_views"),
        ((pl.col("c_msg_rate_28d") + 1e-4) / (pl.col("a_msg_rate_28d") + 1e-4)).alias("ratio_ca_msg_rate"),
        (pl.col("c_age_days") - pl.col("a_age_days")).alias("diff_ca_age"),
        (pl.col("c_recency_hours") - pl.col("a_recency_hours")).alias("diff_ca_recency"),
        # Key domain interactions
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_i2i_cos")).alias("sl_x_i2i_cos"),
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_u2i_cos")).alias("sl_x_u2i_cos"),
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_revisit")).alias("sl_x_revisit"),
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_umsg_i2i")).alias("sl_x_umsg"),
        (pl.col("uc_is_fav").cast(pl.Float32) / (pl.col("uc_log_recency").clip(lower_bound=0.0) + 1.0)).alias("uc_fav_fresh"),
        # Within-request relative ratios & z-scores
        (pl.col("stage1_rrf") / (pl.col("stage1_rrf").max().over("request_id") + 1e-6)).alias("rrf_rel_max"),
        ((pl.col("stage1_rrf") - pl.col("stage1_rrf").mean().over("request_id")) / (pl.col("stage1_rrf").std().over("request_id") + 1e-6)).alias("z_stage1_rrf"),
        ((pl.col("score_u2i_cos") - pl.col("score_u2i_cos").mean().over("request_id")) / (pl.col("score_u2i_cos").std().over("request_id") + 1e-6)).alias("z_u2i_cos"),
        ((pl.col("score_u2i_loc") - pl.col("score_u2i_loc").mean().over("request_id")) / (pl.col("score_u2i_loc").std().over("request_id") + 1e-6)).alias("z_u2i_loc"),
        ((pl.col("score_i2i_cos") - pl.col("score_i2i_cos").mean().over("request_id")) / (pl.col("score_i2i_cos").std().over("request_id") + 1e-6)).alias("z_i2i_cos"),
        (pl.col("score_revisit") / (pl.col("score_revisit").max().over("request_id") + 1e-6)).alias("rev_rel_max"),
        (pl.col("score_u2i_cos") / (pl.col("score_u2i_cos").max().over("request_id") + 1e-6)).alias("u2i_cos_rel_max"),
        (pl.col("score_u2i_loc") / (pl.col("score_u2i_loc").max().over("request_id") + 1e-6)).alias("u2i_loc_rel_max"),
        (pl.col("score_u2i_5m") / (pl.col("score_u2i_5m").max().over("request_id") + 1e-6)).alias("u2i_5m_rel_max"),
        (pl.col("score_i2i_cos") / (pl.col("score_i2i_cos").max().over("request_id") + 1e-6)).alias("i2i_cos_rel_max"),
        (pl.col("score_i2i_loc") / (pl.col("score_i2i_loc").max().over("request_id") + 1e-6)).alias("i2i_loc_rel_max"),
        (pl.col("score_i2i_v2m") / (pl.col("score_i2i_v2m").max().over("request_id") + 1e-6)).alias("i2i_v2m_rel_max"),
        (pl.col("score_umsg_i2i") / (pl.col("score_umsg_i2i").max().over("request_id") + 1e-6)).alias("umsg_rel_max"),
        (pl.col("score_nl_loc") / (pl.col("score_nl_loc").max().over("request_id") + 1e-6)).alias("nl_loc_rel_max"),
        (pl.col("c_msgs_7d").cast(pl.Float32) / (pl.col("c_msgs_7d").max().over("request_id").cast(pl.Float32) + 1.0)).alias("c_msgs_7d_rel_max"),
        (pl.col("c_msg_rate_7d") / (pl.col("c_msg_rate_7d").max().over("request_id") + 1e-6)).alias("c_msg_rate_rel_max"),
        # Within-request ranks of freshness, nearline activity, conversion
        pl.col("c_recency_hours").rank("ordinal", descending=False).over("request_id").cast(pl.Int16).alias("rk_c_recency"),
        pl.col("c_age_days").rank("ordinal", descending=False).over("request_id").cast(pl.Int16).alias("rk_c_age"),
        pl.col("nl_recency_min").rank("ordinal", descending=False).over("request_id").cast(pl.Int16).alias("rk_nl_recency"),
        pl.col("nl_views_6h").rank("ordinal", descending=True).over("request_id").cast(pl.Int16).alias("rk_nl_views_6h"),
        pl.col("c_msg_rate_7d").rank("ordinal", descending=True).over("request_id").cast(pl.Int16).alias("rk_c_msg_rate"),
        pl.col("c_msgs_7d").rank("ordinal", descending=True).over("request_id").cast(pl.Int16).alias("rk_c_msgs_7d"),
        pl.col("c_view_trend").rank("ordinal", descending=True).over("request_id").cast(pl.Int16).alias("rk_c_view_trend"),
        pl.when(pl.col("uc_recency_sec") >= 0)
        .then(pl.col("uc_recency_sec").rank("ordinal", descending=False).over("request_id"))
        .otherwise(pl.lit(999, dtype=pl.UInt32))
        .cast(pl.Int16)
        .alias("uc_recency_rank"),
    ]).drop(["anchor_item_id", "anchor_view_offset_us", "req_hour_floor", "anchor_location_id", "cand_location_id"])

    print(f"  Built {len(df.columns)-2} v3 features for {df.height:,} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def get_feature_cols(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]
