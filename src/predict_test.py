import os
import sys
import json
import time
import gc
import argparse
import numpy as np
import polars as pl
import lightgbm as lgb

from candidates import generate_candidates_for_slice, US_DAY
from features import build_features_for_slice, CAT_FEATURES


def score_and_top10(
    feats_df: pl.DataFrame,
    models: list[lgb.Booster],
    model_names: list[str],
    weights: list[float],
    feat_cols: list[str],
    cat_maps: dict,
    num_threads: int = 4,
) -> pl.DataFrame:
    """Predict with the 4-model ensemble, z-score normalize per request, blend, and return top-10 per request."""
    exprs = [
        pl.col(c).replace_strict(cat_maps[c], default=-1).cast(pl.Int32).alias(c)
        for c in CAT_FEATURES
    ]
    df_enc = feats_df.with_columns(exprs)

    X = np.empty((df_enc.height, len(feat_cols)), dtype=np.float32)
    for j, c in enumerate(feat_cols):
        X[:, j] = df_enc[c].to_numpy().astype(np.float32, copy=False)

    pred_cols = {}
    for m, name in zip(models, model_names):
        p = m.predict(X, num_threads=num_threads).astype(np.float32)
        if name == "lgb_bin":
            p = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32)
        pred_cols[name] = p

    pred_df = pl.DataFrame({
        "request_id": feats_df["request_id"],
        "item_id": feats_df["item_id"],
        **pred_cols,
    })

    # Per-request z-score normalization & weighted blend
    z_exprs = [
        ((pl.col(c) - pl.col(c).mean().over("request_id")) / (pl.col(c).std().over("request_id") + 1e-6)).alias(f"{c}_z")
        for c in model_names
    ]
    pred_df = pred_df.with_columns(z_exprs)

    blend_expr = pl.lit(0.0, dtype=pl.Float32)
    for c, w in zip(model_names, weights):
        blend_expr = blend_expr + pl.col(f"{c}_z") * pl.lit(float(w), dtype=pl.Float32)

    top10 = (
        pred_df.with_columns(blend_expr.alias("blend_score"))
        .sort(["request_id", "blend_score"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(10)
        .select(["request_id", "item_id"])
    )
    return top10


def fill_missing_up_to_10(
    top10_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
) -> pl.DataFrame:
    """Ensure every request has up to 10 valid catalog items (fallback to catalog pool if <10)."""
    cnts = top10_df.group_by("request_id").len().rename({"len": "n_pred"})
    need_fill = (
        requests_df.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"])
        .join(cnts, on="request_id", how="left")
        .with_columns(pl.col("n_pred").fill_null(0))
        .filter(pl.col("n_pred") < 10)
    )
    if need_fill.height == 0:
        return top10_df

    print(f"  Filling {need_fill.height:,} requests with <10 candidates from catalog fallback...")
    need_fill = need_fill.join(
        catalog.select(["item_id", "microcat_id", "region_id"]).rename({"item_id": "anchor_item_id"}),
        on="anchor_item_id",
        how="left",
    )
    mr_needed = need_fill.select(["microcat_id", "region_id"]).unique()
    cat_pool = (
        catalog.join(mr_needed, on=["microcat_id", "region_id"], how="inner")
        .group_by(["microcat_id", "region_id"])
        .head(25)
        .select(["microcat_id", "region_id", "item_id"])
    )

    # Already messaged by these users <= anchor_view_offset_us
    u_needed = need_fill.select("user_id").unique()
    u_msgs = (
        pl.scan_parquet(history_path)
        .filter(pl.col("event_type") == "first_text_message")
        .join(u_needed.lazy(), on="user_id", how="inner")
        .group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").min().alias("first_msg_t"))
        .collect()
    )

    fallback = (
        need_fill.join(cat_pool, on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(u_msgs, on=["user_id", "item_id"], how="left")
        .filter(pl.col("first_msg_t").is_null())
        .select(["request_id", "item_id"])
        .join(top10_df, on=["request_id", "item_id"], how="anti")
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("is_fb"))
    )

    combined = (
        pl.concat([
            top10_df.with_columns(pl.lit(0, dtype=pl.Int8).alias("is_fb")),
            fallback,
        ], how="vertical")
        .group_by("request_id", maintain_order=True)
        .head(10)
        .select(["request_id", "item_id"])
    )
    return combined


def format_and_save_csv(
    top10_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    out_path: str,
):
    """Format as exact UTF-8 CSV: request_id,item_ids (space-separated, preserving requests_df order)."""
    grouped = (
        top10_df.with_columns(pl.col("item_id").cast(pl.String))
        .group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").str.join(" ").alias("item_ids"))
    )
    out = (
        requests_df.select(["request_id"])
        .join(grouped, on="request_id", how="left")
        .with_columns(pl.col("item_ids").fill_null(""))
    )
    out.write_csv(out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Saved {out_path}: {out.height:,} rows, {size_mb:.2f} MB")
    return out


def verify_submission(
    sub_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    catalog: pl.DataFrame,
    history_path: str = "data/history.parquet",
    name: str = "answer.csv",
):
    """Strict verification of all Stepik / business rules."""
    print(f"\n=== VERIFYING {name} ===")
    assert sub_df.height == requests_df.height, f"Row count mismatch: {sub_df.height} != {requests_df.height}"
    assert sub_df.columns == ["request_id", "item_ids"], f"Bad columns: {sub_df.columns}"
    assert (sub_df["request_id"] == requests_df["request_id"]).all(), "request_id order mismatch!"

    exploded = (
        sub_df.filter(pl.col("item_ids") != "")
        .with_columns(pl.col("item_ids").str.split(" ").alias("items"))
        .explode("items")
        .with_columns(pl.col("items").cast(pl.Int32).alias("item_id"))
        .select(["request_id", "item_id"])
    )
    n_empty = (sub_df["item_ids"] == "").sum()
    avg_len = exploded.height / sub_df.height
    dup_cnt = exploded.height - exploded.unique().height
    assert dup_cnt == 0, f"Found {dup_cnt} duplicate items within requests!"

    max_len = exploded.group_by("request_id").len()["len"].max()
    assert max_len <= 10, f"Found request with >10 items: {max_len}"

    # Check catalog membership, microcat/region match, and != anchor_item_id
    req_meta = requests_df.join(
        catalog.rename({"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg"}),
        on="anchor_item_id",
        how="left",
    )
    chk = (
        exploded.join(req_meta.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", "a_mc", "a_reg"]), on="request_id", how="inner")
        .join(catalog.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="left")
    )
    n_not_in_cat = chk["microcat_id"].is_null().sum()
    n_wrong_mc = (chk["microcat_id"] != chk["a_mc"]).sum()
    n_wrong_reg = (chk["region_id"] != chk["a_reg"]).sum()
    n_self = (chk["item_id"] == chk["anchor_item_id"]).sum()

    assert n_not_in_cat == 0, f"Items not in catalog: {n_not_in_cat}"
    assert n_wrong_mc == 0, f"Wrong microcat_id: {n_wrong_mc}"
    assert n_wrong_reg == 0, f"Wrong region_id: {n_wrong_reg}"
    assert n_self == 0, f"Recommended anchor_item_id itself: {n_self}"

    # Check already-messaged anywhere in history (<= 0, matching Stepik checker!)
    u_set = requests_df.select("user_id").unique()
    u_msgs = (
        pl.scan_parquet(history_path)
        .filter(pl.col("event_type") == "first_text_message")
        .join(u_set.lazy(), on="user_id", how="inner")
        .select(["user_id", "item_id"])
        .unique()
        .collect()
    )
    msg_chk = chk.join(u_msgs, on=["user_id", "item_id"], how="inner")
    assert msg_chk.height == 0, f"Recommended already-messaged items: {msg_chk.height}"

    print(
        f"  PASSED ALL CHECKS! rows={sub_df.height:,} | avg_items={avg_len:.2f} | "
        f"empty={n_empty} | dups=0 | not_in_cat=0 | wrong_mc=0 | wrong_reg=0 | self=0 | already_msg=0"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-test", action="store_true", help="Generate only answer.csv for requests.parquet")
    parser.add_argument("--threads", type=int, default=4, help="Number of CPU threads for LightGBM")
    args = parser.parse_args()

    t0 = time.time()
    catalog = pl.read_parquet("data/catalog.parquet")
    req_test = pl.read_parquet("data/requests.parquet")

    with open("work/models_v2/meta.json") as f:
        meta = json.load(f)
    with open("work/models_v2/blend.json") as f:
        blend_cfg = json.load(f)

    feat_cols = meta["feat_cols"]
    cat_maps = {k: {int(kk): vv for kk, vv in v.items()} for k, v in meta["cat_maps"].items()}
    model_names = blend_cfg["models"]
    weights = blend_cfg["weights"]

    model_files = {
        "lgb_rank": "work/models_v2/lgb_lambdarank.txt",
        "lgb_xendcg": "work/models_v2/lgb_xendcg.txt",
        "lgb_et": "work/models_v2/lgb_extratrees.txt",
        "lgb_bin": "work/models_v2/lgb_binary.txt",
    }
    models = [lgb.Booster(model_file=model_files[m]) for m in model_names]
    print(f"Loaded {len(models)} models with weights {weights} (threads={args.threads})", flush=True)

    if args.only_test:
        print(f"\nProcessing requests.parquet ({req_test.height:,} rows)...", flush=True)
        cands = generate_candidates_for_slice(req_test, t_cut=0, catalog=catalog, max_candidates=150)
        feats = build_features_for_slice(cands, req_test, t_cut=0, catalog=catalog)
        top10 = score_and_top10(feats, models, model_names, weights, feat_cols, cat_maps, num_threads=args.threads)
        top10 = fill_missing_up_to_10(top10, req_test, catalog)
        sub_test = format_and_save_csv(top10, req_test, "answer.csv")
        verify_submission(sub_test, req_test, catalog, name="answer.csv")
        assert os.path.getsize("answer.csv") <= 5 * 1024 * 1024, "answer.csv exceeds 5 MB limit!"
        print(f"\nDONE answer.csv in {time.time()-t0:.1f}s!", flush=True)
        return

    req_extra = pl.read_parquet("data/requests_extra.parquet")

    # Attach microcat_id to requests_extra so we can chunk cleanly by microcat_id batches (~60k reqs/chunk)
    req_extra_mc = req_extra.join(
        catalog.select(["item_id", "microcat_id", "region_id", "location_id"]).rename({"item_id": "anchor_item_id"}),
        on="anchor_item_id",
        how="left",
    )
    mc_counts = req_extra_mc.group_by("microcat_id").len().sort("len", descending=True)

    # Group microcats into chunks of <= 75,000 requests
    chunks = []
    cur_mcs, cur_n = [], 0
    for row in mc_counts.iter_rows():
        mc, cnt = row
        if cur_n > 0 and cur_n + cnt > 75000:
            chunks.append(cur_mcs)
            cur_mcs, cur_n = [mc], cnt
        else:
            cur_mcs.append(mc)
            cur_n += cnt
    if cur_mcs:
        chunks.append(cur_mcs)

    print(f"\nProcessing requests_extra ({req_extra.height:,} rows) in {len(chunks)} microcat chunks...", flush=True)
    all_top10 = []
    for idx, mc_list in enumerate(chunks, 1):
        tc = time.time()
        sub_req = req_extra_mc.filter(pl.col("microcat_id").is_in(mc_list))
        print(f"\n--- Chunk {idx}/{len(chunks)}: {sub_req.height:,} requests ({len(mc_list)} microcats) ---", flush=True)
        cands = generate_candidates_for_slice(sub_req, t_cut=0, catalog=catalog, max_candidates=150)
        feats = build_features_for_slice(cands, sub_req, t_cut=0, catalog=catalog)
        top10 = score_and_top10(feats, models, model_names, weights, feat_cols, cat_maps, num_threads=args.threads)
        all_top10.append(top10)
        del cands, feats, top10
        gc.collect()
        print(f"  Chunk {idx} finished in {time.time()-tc:.1f}s", flush=True)

    full_top10 = pl.concat(all_top10, how="vertical")
    full_top10 = fill_missing_up_to_10(full_top10, req_extra, catalog)

    # Save answer_extra.csv & answer.csv (answer.csv is exact subset for requests.parquet!)
    sub_extra = format_and_save_csv(full_top10, req_extra, "answer_extra.csv")
    test_top10 = full_top10.join(req_test.select(["request_id"]), on="request_id", how="inner")
    sub_test = format_and_save_csv(test_top10, req_test, "answer.csv")

    verify_submission(sub_test, req_test, catalog, name="answer.csv")
    verify_submission(sub_extra, req_extra, catalog, name="answer_extra.csv")

    assert os.path.getsize("answer.csv") <= 5 * 1024 * 1024, "answer.csv exceeds 5 MB limit!"
    print(f"\nALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
