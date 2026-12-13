import polars as pl
import time

t0 = time.time()

print("=== LOADING METADATA & SCHEMAS ===")
for name in ["catalog", "history", "requests", "requests_extra"]:
    lf = pl.scan_parquet(f"data/{name}.parquet")
    schema = lf.collect_schema()
    n_rows = lf.select(pl.len()).collect().item()
    print(f"\n[{name}.parquet] rows={n_rows:,}")
    print("  schema:", dict(schema))

catalog = pl.read_parquet("data/catalog.parquet")
req = pl.read_parquet("data/requests.parquet")
req_extra = pl.read_parquet("data/requests_extra.parquet")

print("\n=== CATALOG STATS ===")
print(catalog.null_count())
print("Unique counts:", {c: catalog[c].n_unique() for c in catalog.columns})
print(catalog.head(5))

print("\n=== REQUESTS STATS ===")
print("req null_count:", req.null_count().to_dict(as_series=False))
print("req unique:", {c: req[c].n_unique() for c in req.columns})
print("req_extra unique:", {c: req_extra[c].n_unique() for c in req_extra.columns})
print("req head:\n", req.head(5))

US_PER_DAY = 86400 * 1_000_000
for name, df, col in [("req", req, "anchor_view_offset_us"), ("req_extra", req_extra, "anchor_view_offset_us")]:
    mn, mx, med = df[col].min(), df[col].max(), df[col].median()
    print(f"{name} {col}: min={mn:,} ({mn/US_PER_DAY:.2f}d), median={med:,.0f} ({med/US_PER_DAY:.2f}d), max={mx:,} ({mx/US_PER_DAY:.2f}d)")

# Check if req is exact subset of req_extra
in_extra = req.join(req_extra.select(["request_id"]), on="request_id", how="inner").height
print(f"req in req_extra by request_id: {in_extra:,} / {req.height:,}")

# Check anchor_item_id in catalog
cat_items = catalog.select(["item_id"])
print("req anchor_item_id in catalog:", req.join(cat_items, left_on="anchor_item_id", right_on="item_id", how="inner").height, "/", req.height)
print("req_extra anchor_item_id in catalog:", req_extra.join(cat_items, left_on="anchor_item_id", right_on="item_id", how="inner").height, "/", req_extra.height)

print("\n=== HISTORY STATS (LAZY) ===")
hist = pl.scan_parquet("data/history.parquet")
h_stats = hist.select([
    pl.len().alias("n_rows"),
    pl.col("user_id").n_unique().alias("n_users"),
    pl.col("item_id").n_unique().alias("n_items"),
    pl.col("microcat_id").n_unique().alias("n_microcats"),
    pl.col("location_id").n_unique().alias("n_locations"),
    pl.col("region_id").n_unique().alias("n_regions"),
    pl.col("event_time_offset_us").min().alias("t_min"),
    pl.col("event_time_offset_us").max().alias("t_max"),
    pl.col("event_time_offset_us").median().alias("t_med"),
]).collect()
print(h_stats)
t_min = h_stats["t_min"][0]
t_max = h_stats["t_max"][0]
print(f"history time span: {t_min/US_PER_DAY:.2f}d to {t_max/US_PER_DAY:.2f}d (duration={(t_max-t_min)/US_PER_DAY:.2f}d)")

print("\nEvent types:")
print(hist.group_by("event_type").len().sort("len", descending=True).collect())

print("\nNull counts in history:")
print(hist.null_count().collect())

# Overlap between history and requests
hist_users = hist.select("user_id").unique()
hist_items = hist.select("item_id").unique()

req_u_in_h = req.lazy().join(hist_users, on="user_id", how="inner").select(pl.len()).collect().item()
req_i_in_h = req.lazy().join(hist_items, left_on="anchor_item_id", right_on="item_id", how="inner").select(pl.len()).collect().item()
reqe_u_in_h = req_extra.lazy().join(hist_users, on="user_id", how="inner").select(pl.len()).collect().item()
reqe_i_in_h = req_extra.lazy().join(hist_items, left_on="anchor_item_id", right_on="item_id", how="inner").select(pl.len()).collect().item()
h_i_in_cat = hist_items.join(catalog.lazy().select("item_id"), on="item_id", how="inner").select(pl.len()).collect().item()

print(f"\nOverlaps:")
print(f"  req users in history:       {req_u_in_h:,} / {req.height:,} ({100*req_u_in_h/req.height:.2f}%)")
print(f"  req anchor_items in hist:   {req_i_in_h:,} / {req.height:,} ({100*req_i_in_h/req.height:.2f}%)")
print(f"  req_extra users in history: {reqe_u_in_h:,} / {req_extra.height:,} ({100*reqe_u_in_h/req_extra.height:.2f}%)")
print(f"  req_extra anchors in hist:  {reqe_i_in_h:,} / {req_extra.height:,} ({100*reqe_i_in_h/req_extra.height:.2f}%)")
print(f"  hist unique items in cat:   {h_i_in_cat:,} / {h_stats['n_items'][0]:,} ({100*h_i_in_cat/h_stats['n_items'][0]:.2f}%)")

# Check per-user time relationship between history and requests
user_t_bounds = hist.group_by("user_id").agg([
    pl.col("event_time_offset_us").min().alias("u_t_min"),
    pl.col("event_time_offset_us").max().alias("u_t_max"),
    pl.len().alias("u_events"),
])
req_t_check = req.lazy().join(user_t_bounds, on="user_id", how="left").collect()
print("\nRequest time vs user history max time (for users in history):")
in_h = req_t_check.filter(pl.col("u_t_max").is_not_null())
diff = (in_h["anchor_view_offset_us"] - in_h["u_t_max"]) / 1e6  # seconds
print(f"  anchor_view > u_t_max:  {(diff > 0).sum():,} ({100*(diff > 0).mean():.2f}%)")
print(f"  anchor_view == u_t_max: {(diff == 0).sum():,} ({100*(diff == 0).mean():.2f}%)")
print(f"  anchor_view < u_t_max:  {(diff < 0).sum():,} ({100*(diff < 0).mean():.2f}%)")
print(f"  diff quantiles (sec): min={diff.min():.1f}, p10={diff.quantile(0.1):.1f}, p50={diff.median():.1f}, p90={diff.quantile(0.9):.1f}, max={diff.max():.1f}")

print(f"\nDone in {time.time() - t0:.1f}s")
