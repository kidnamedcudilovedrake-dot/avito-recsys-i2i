import polars as pl

catalog = pl.read_parquet("data/catalog.parquet")
req = pl.read_parquet("data/requests.parquet")
req_extra = pl.read_parquet("data/requests_extra.parquet")
hist = pl.scan_parquet("data/history.parquet")

# 1. Inspect one user from req in history
sample_uid = req["user_id"][0]
print(f"=== SAMPLE USER {sample_uid} ===")
print("Requests for this user:")
print(req.filter(pl.col("user_id") == sample_uid).sort("anchor_view_offset_us"))
print("Requests_extra for this user:")
print(req_extra.filter(pl.col("user_id") == sample_uid).sort("anchor_view_offset_us"))
print("History for this user in last 24h:")
u_hist = hist.filter((pl.col("user_id") == sample_uid) & (pl.col("event_time_offset_us") >= -86400 * 1_000_000)).sort("event_time_offset_us").collect()
print(u_hist)

# 2. Check if every (user_id, anchor_item_id, anchor_view_offset_us) exists in history
last_6h = hist.filter(pl.col("event_time_offset_us") >= -21600 * 1_000_000)
n_last_6h = last_6h.select(pl.len()).collect().item()
n_last_6h_views = last_6h.filter(pl.col("event_type") == "view").select(pl.len()).collect().item()
print(f"\n=== LAST 6H IN HISTORY ===")
print(f"Total events in [-6h, 0]: {n_last_6h:,} (views: {n_last_6h_views:,})")

req_match = req.lazy().join(
    last_6h.select(["user_id", "item_id", "event_time_offset_us", "event_type"]),
    left_on=["user_id", "anchor_item_id", "anchor_view_offset_us"],
    right_on=["user_id", "item_id", "event_time_offset_us"],
    how="left"
).collect()
print("req exact match in history by (user, item, time):")
print(req_match.group_by("event_type").len())

# 3. Check item catalog coverage in last 6h vs older history
hist_by_day = hist.with_columns(
    (pl.col("event_time_offset_us") // (86400 * 1_000_000)).alias("day")
).join(
    catalog.lazy().select(["item_id"]).with_columns(pl.lit(1).alias("in_cat")),
    on="item_id", how="left"
).group_by("day").agg([
    pl.len().alias("events"),
    pl.col("in_cat").is_not_null().mean().alias("in_cat_rate"),
]).sort("day").collect()
print("\n=== HISTORY BY DAY (in_catalog rate) ===")
print(hist_by_day.head(5))
print(hist_by_day.tail(10))

# 4. Check same microcat / location / region transitions for consecutive user events in last 2 days
print("\n=== TRANSITION CONSISTENCY (last 2 days sample) ===")
recent = hist.filter(pl.col("event_time_offset_us") >= -2 * 86400 * 1_000_000).sort(["user_id", "event_time_offset_us"]).collect()
trans = recent.with_columns([
    pl.col("item_id").shift(-1).over("user_id").alias("next_item"),
    pl.col("event_type").shift(-1).over("user_id").alias("next_type"),
    pl.col("event_time_offset_us").shift(-1).over("user_id").alias("next_time"),
    pl.col("microcat_id").shift(-1).over("user_id").alias("next_microcat"),
    pl.col("location_id").shift(-1).over("user_id").alias("next_location"),
    pl.col("region_id").shift(-1).over("user_id").alias("next_region"),
]).filter(
    pl.col("next_item").is_not_null() & (pl.col("item_id") != pl.col("next_item"))
).with_columns(
    ((pl.col("next_time") - pl.col("event_time_offset_us")) / 1e6).alias("dt_sec")
)

for label, flt in [
    ("all next diff-item", pl.lit(True)),
    ("within 10 min", pl.col("dt_sec") <= 600),
    ("within 6 hours", pl.col("dt_sec") <= 21600),
    ("next is favorite", pl.col("next_type") == "favorite"),
    ("next is message", pl.col("next_type") == "first_text_message"),
]:
    sub = trans.filter(flt)
    print(f"  {label:22s}: n={sub.height:9,} | same_microcat={ (sub['microcat_id']==sub['next_microcat']).mean():.4f} | same_loc={ (sub['location_id']==sub['next_location']).mean():.4f} | same_reg={ (sub['region_id']==sub['next_region']).mean():.4f}")

# 5. Check anchor item frequency in history (cold-start analysis!)
item_counts = hist.group_by("item_id").len().rename({"len": "hist_cnt"})
req_item_cnts = req.lazy().join(item_counts, left_on="anchor_item_id", right_on="item_id", how="left").collect()
cnts = req_item_cnts["hist_cnt"]
print("\n=== ANCHOR ITEM FREQUENCY IN HISTORY (requests.parquet) ===")
for q in [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]:
    print(f"  q={q:4.2f}: {cnts.quantile(q):.1f}")
print(f"  hist_cnt == 1: {(cnts == 1).mean()*100:.2f}% | <= 5: {(cnts <= 5).mean()*100:.2f}% | <= 20: {(cnts <= 20).mean()*100:.2f}%")
