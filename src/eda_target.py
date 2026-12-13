import polars as pl
import time

t0 = time.time()
US_HOUR = 3600 * 1_000_000
US_DAY = 24 * US_HOUR

catalog = pl.read_parquet("data/catalog.parquet")
req = pl.read_parquet("data/requests.parquet")
req_extra = pl.read_parquet("data/requests_extra.parquet")

# 1. Check nulls in region_id for requests anchor items
req_cat = req.join(catalog, left_on="anchor_item_id", right_on="item_id", how="left")
reqe_cat = req_extra.join(catalog, left_on="anchor_item_id", right_on="item_id", how="left")
print("=== ANCHOR ITEM METADATA NULLS ===")
print("req nulls:", req_cat.null_count().to_dict(as_series=False))
print("req_extra nulls:", reqe_cat.null_count().to_dict(as_series=False))

# Check how many catalog items per (microcat_id, region_id)
mc_reg_sizes = catalog.group_by(["microcat_id", "region_id"]).len().rename({"len": "cat_pool_size"})
req_pool = req_cat.join(mc_reg_sizes, on=["microcat_id", "region_id"], how="left")
print("Candidate pool size in catalog per request (same microcat & region):")
for q in [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]:
    print(f"  q={q:4.2f}: {req_pool['cat_pool_size'].quantile(q):,.0f}")

# 2. Simulate validation split: t_val = -24h
# Requests: views in [-30h, -24h] of items in catalog
# Target R_q: first_text_message in (-24h, 0] of items in catalog, same microcat & region, != anchor_item_id, not messaged before -24h
t_val = -US_DAY
t_req_start = t_val - 6 * US_HOUR

hist = pl.scan_parquet("data/history.parquet")

# Future messages in (-24h, 0]
future_msgs = (
    hist.filter((pl.col("event_time_offset_us") > t_val) & (pl.col("event_type") == "first_text_message"))
    .select(["user_id", "item_id", "event_time_offset_us"])
    .join(catalog.lazy(), on="item_id", how="inner")
    .group_by(["user_id", "item_id", "microcat_id", "region_id", "location_id"])
    .agg(pl.col("event_time_offset_us").min().alias("msg_time"))
    .collect()
)
print(f"\n=== VALIDATION SIMULATION (t_val = -24h) ===")
print(f"Future (user, item) messages in (-24h, 0] in catalog: {future_msgs.height:,} (unique users: {future_msgs['user_id'].n_unique():,})")

# Remove items already messaged by user <= t_val
past_msgs = (
    hist.filter((pl.col("event_time_offset_us") <= t_val) & (pl.col("event_type") == "first_text_message"))
    .select(["user_id", "item_id"])
    .unique()
    .collect()
)
future_msgs = future_msgs.join(past_msgs, on=["user_id", "item_id"], how="anti")
print(f"After excluding already-messaged <= t_val: {future_msgs.height:,}")

# Validation requests: views in [-30h, -24h] for users who have >= 1 future message
msg_users = future_msgs.select("user_id").unique()
val_views = (
    hist.filter(
        (pl.col("event_time_offset_us") >= t_req_start)
        & (pl.col("event_time_offset_us") <= t_val)
        & (pl.col("event_type") == "view")
    )
    .join(msg_users.lazy(), on="user_id", how="inner")
    .select(["user_id", "item_id", "event_time_offset_us"])
    .rename({"item_id": "anchor_item_id", "event_time_offset_us": "anchor_view_offset_us"})
    .join(catalog.lazy().rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"}), on="anchor_item_id", how="inner")
    .group_by(["user_id", "anchor_item_id", "microcat_id", "region_id", "anchor_location_id"])
    .agg(pl.col("anchor_view_offset_us").max())  # deduplicate same (user, anchor) in 6h window
    .collect()
)
print(f"Candidate val requests (users with future msg): {val_views.height:,}")

# Join val requests with eligible future_msgs (same user, microcat, region, item != anchor)
val_pairs = (
    val_views.join(
        future_msgs.rename({"item_id": "target_item_id", "location_id": "target_location_id"}),
        on=["user_id", "microcat_id", "region_id"],
        how="inner",
    )
    .filter(pl.col("target_item_id") != pl.col("anchor_item_id"))
)
n_val_reqs = val_pairs.select(["user_id", "anchor_item_id"]).unique().height
print(f"Val requests with |R_q| >= 1: {n_val_reqs:,} | total (req, target) pairs: {val_pairs.height:,} | avg |R_q|: {val_pairs.height/n_val_reqs:.3f}")

# Decompose target items: were they previously viewed or favorited by the user BEFORE anchor_view_offset_us (and BEFORE t_val)?
val_users = val_pairs.select("user_id").unique()
user_past = (
    hist.filter(pl.col("event_time_offset_us") <= t_val)
    .join(val_users.lazy(), on="user_id", how="inner")
    .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
    .collect()
)

# Aggregate per (user_id, item_id) first/last time of view/fav
user_item_past = (
    user_past.group_by(["user_id", "item_id"])
    .agg([
        (pl.col("event_type") == "view").any().alias("seen_view_tval"),
        (pl.col("event_type") == "favorite").any().alias("seen_fav_tval"),
        pl.col("event_time_offset_us").min().alias("first_t"),
        pl.col("event_time_offset_us").max().alias("last_t"),
    ])
)

vp = val_pairs.join(
    user_item_past,
    left_on=["user_id", "target_item_id"],
    right_on=["user_id", "item_id"],
    how="left"
).with_columns([
    pl.col("seen_view_tval").fill_null(False),
    pl.col("seen_fav_tval").fill_null(False),
    (pl.col("first_t") <= pl.col("anchor_view_offset_us")).fill_null(False).alias("seen_before_anchor"),
])

# Also check if target_item_id had ANY history before t_val (cold vs warm target item)
target_items = val_pairs.select(pl.col("target_item_id").alias("item_id")).unique()
target_item_cnt = (
    hist.filter(pl.col("event_time_offset_us") <= t_val)
    .join(target_items.lazy(), on="item_id", how="inner")
    .group_by("item_id").len().rename({"len": "target_hist_cnt"})
    .collect()
)
vp = vp.join(target_item_cnt, left_on="target_item_id", right_on="item_id", how="left").with_columns(
    pl.col("target_hist_cnt").fill_null(0)
)

print("\n=== TARGET R_q DECOMPOSITION ===")
print(f"  Already seen by user <= t_val (any):      {(vp['seen_view_tval'] | vp['seen_fav_tval']).mean()*100:.2f}%")
print(f"    - already favorited <= t_val:           {vp['seen_fav_tval'].mean()*100:.2f}%")
print(f"    - already viewed <= t_val:              {vp['seen_view_tval'].mean()*100:.2f}%")
print(f"    - already seen <= anchor_view_offset:   {vp['seen_before_anchor'].mean()*100:.2f}%")
print(f"  Brand-new to user (not seen <= t_val):    {(~(vp['seen_view_tval'] | vp['seen_fav_tval'])).mean()*100:.2f}%")
print(f"  Same location_id as anchor:               {(vp['anchor_location_id'] == vp['target_location_id']).mean()*100:.2f}%")
print(f"  Target item has 0 events <= t_val (cold): {(vp['target_hist_cnt'] == 0).mean()*100:.2f}%")
print(f"  Target item has >=1 event <= t_val:       {(vp['target_hist_cnt'] >= 1).mean()*100:.2f}%")
print(f"  Target item has >=5 events <= t_val:      {(vp['target_hist_cnt'] >= 5).mean()*100:.2f}%")

print(f"\nDone in {time.time() - t0:.1f}s")
