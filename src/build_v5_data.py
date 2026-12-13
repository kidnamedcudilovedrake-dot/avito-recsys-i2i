import os
import time
import polars as pl

from ease_markov import compute_ease_and_markov, merge_v4_with_ease_markov, US_DAY
from features_v4 import build_features_v4


def add_ease_markov_derived(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_ease_u2i")).alias("sl_x_ease_u2i"),
        (pl.col("same_location").cast(pl.Float32) * pl.col("score_ease_i2i")).alias("sl_x_ease_i2i"),
        (pl.col("score_ease_u2i") / (pl.col("score_ease_u2i").max().over("request_id") + 1e-6)).alias("ease_u2i_rel_max"),
        (pl.col("score_ease_i2i") / (pl.col("score_ease_i2i").max().over("request_id") + 1e-6)).alias("ease_i2i_rel_max"),
        (pl.col("score_markov") / (pl.col("score_markov").max().over("request_id") + 1e-6)).alias("markov_rel_max"),
        ((pl.col("score_ease_u2i") - pl.col("score_ease_u2i").mean().over("request_id")) / (pl.col("score_ease_u2i").std().over("request_id") + 1e-6)).alias("z_ease_u2i"),
        ((pl.col("score_ease_i2i") - pl.col("score_ease_i2i").mean().over("request_id")) / (pl.col("score_ease_i2i").std().over("request_id") + 1e-6)).alias("z_ease_i2i"),
    ])


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs("work/feats_v5", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    for name, d, use_hcat in [
        ("val", 1, False),
        ("train_d2", 2, True),
        ("train_d3", 3, True),
        ("train_d4", 4, True),
    ]:
        out_path = f"work/feats_v5/{name}_feats.parquet"
        if os.path.exists(out_path):
            print(f"[{name}] cached, skipping.", flush=True)
            continue
        print(f"\n=== Building v5 (v4 + EASE + Markov) for {name} (t_cut=-{d}d) ===", flush=True)
        reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
        tgts = pl.read_parquet(f"work/slices/{name}_targets.parquet")
        c4 = pl.read_parquet(f"work/cands_v4/{name}_cands.parquet")

        em = compute_ease_and_markov(reqs, t_cut=-d * US_DAY, catalog=catalog, use_historical_catalog=use_hcat)
        c5 = merge_v4_with_ease_markov(c4, em, max_candidates=180)
        print(f"  Merged v5 cands: {c5.height:,} ({c5.height/reqs.height:.1f}/req)", flush=True)

        df = build_features_v4(c5, reqs, t_cut=-d * US_DAY, catalog=catalog, use_historical_catalog=use_hcat)
        df = add_ease_markov_derived(df)
        df = df.join(
            tgts.with_columns(pl.lit(1, dtype=pl.Int8).alias("label")),
            left_on=["request_id", "item_id"],
            right_on=["request_id", "target_item_id"],
            how="left",
        ).with_columns(pl.col("label").fill_null(0))
        df.write_parquet(out_path)
        print(f"  Saved {out_path} ({len(df.columns)-3} features)", flush=True)

    print(f"\nALL v5 FEATURES READY in {time.time()-t0:.1f}s!", flush=True)
