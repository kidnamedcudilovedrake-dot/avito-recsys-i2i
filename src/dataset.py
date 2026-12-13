import os
import polars as pl

US_HOUR = 3600 * 1_000_000
US_DAY = 24 * US_HOUR


def build_time_slice(
    t_cut: int,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    req_window_hours: int = 6,
    target_window_hours: int = 24,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Construct a leak-free (requests, targets) slice at cutoff timestamp `t_cut`.
    - Requests: deduplicated (user_id, anchor_item_id) views in [t_cut - req_window_hours, t_cut]
      for active catalog items, keeping only requests with |R_q| >= 1.
    - Targets R_q: eligible active catalog items (same microcat_id & region_id, != anchor_item_id,
      not messaged by user <= t_cut) that received `first_text_message` in (t_cut, t_cut + target_window_hours].
    """
    t_req_start = t_cut - req_window_hours * US_HOUR
    t_tgt_end = t_cut + target_window_hours * US_HOUR

    hist = pl.scan_parquet(history_path)
    cat_lazy = catalog.lazy().filter(pl.col("region_id").is_not_null())

    # 1. Future first_text_message in (t_cut, t_tgt_end] for active catalog items
    future_msgs = (
        hist.filter(
            (pl.col("event_time_offset_us") > t_cut)
            & (pl.col("event_time_offset_us") <= t_tgt_end)
            & (pl.col("event_type") == "first_text_message")
        )
        .select(["user_id", "item_id"])
        .unique()
        .join(cat_lazy.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="inner")
        .collect()
    )

    # 2. Exclude items already messaged by user <= t_cut
    msg_users = future_msgs.select("user_id").unique()
    past_msgs = (
        hist.filter(
            (pl.col("event_time_offset_us") <= t_cut)
            & (pl.col("event_type") == "first_text_message")
        )
        .join(msg_users.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id"])
        .unique()
        .collect()
    )
    future_msgs = future_msgs.join(past_msgs, on=["user_id", "item_id"], how="anti")
    msg_users = future_msgs.select("user_id").unique()

    # 3. Requests: views in [t_req_start, t_cut] for users with >= 1 eligible future message
    views = (
        hist.filter(
            (pl.col("event_time_offset_us") >= t_req_start)
            & (pl.col("event_time_offset_us") <= t_cut)
            & (pl.col("event_type") == "view")
        )
        .join(msg_users.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id", "event_time_offset_us"])
        .rename({"item_id": "anchor_item_id", "event_time_offset_us": "anchor_view_offset_us"})
        .join(
            cat_lazy.select(["item_id", "microcat_id", "region_id", "location_id"]).rename(
                {"item_id": "anchor_item_id"}
            ),
            on="anchor_item_id",
            how="inner",
        )
        .group_by(["user_id", "anchor_item_id", "microcat_id", "region_id", "location_id"])
        .agg(pl.col("anchor_view_offset_us").max())
        .collect()
    )

    # 4. Pair requests with eligible targets (same microcat & region, target != anchor)
    pairs = (
        views.join(
            future_msgs.rename({"item_id": "target_item_id"}),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(pl.col("target_item_id") != pl.col("anchor_item_id"))
        .with_columns(
            (
                pl.lit("r_")
                + pl.col("user_id").cast(pl.String)
                + pl.lit("_")
                + pl.col("anchor_item_id").cast(pl.String)
            ).alias("request_id")
        )
    )

    requests_df = (
        pairs.select([
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "microcat_id",
            "region_id",
            "location_id",
        ])
        .unique(subset=["request_id"])
        .sort("request_id")
    )
    targets_df = pairs.select(["request_id", "target_item_id"]).unique()

    return requests_df, targets_df


if __name__ == "__main__":
    import time
    t0 = time.time()
    os.makedirs("work/slices", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    # Build validation slice (t_cut = -1d) and 3 training slices (-2d, -3d, -4d)
    for name, days_ago in [("val", 1), ("train_d2", 2), ("train_d3", 3), ("train_d4", 4)]:
        t_cut = -days_ago * US_DAY
        reqs, tgts = build_time_slice(t_cut, catalog)
        reqs.write_parquet(f"work/slices/{name}_requests.parquet")
        tgts.write_parquet(f"work/slices/{name}_targets.parquet")
        print(
            f"[{name:8s}] t_cut=-{days_ago}d | reqs={reqs.height:7,} | users={reqs['user_id'].n_unique():6,} | "
            f"targets={tgts.height:7,} | avg|R_q|={tgts.height/reqs.height:.3f}"
        )
    print(f"Done in {time.time() - t0:.1f}s")
