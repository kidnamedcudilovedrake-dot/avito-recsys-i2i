import os
import time
import gc
import polars as pl

from dataset import build_time_slice, US_DAY
from candidates_v4 import generate_candidates_v4
from ease_markov import compute_ease_and_markov, merge_v4_with_ease_markov
from rp3_bm25 import compute_rp3_bm25, merge_v5_with_rp3_bm25, add_rp3_bm25_derived
from features_v4 import build_features_v4
from build_v5_data import add_ease_markov_derived


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs("work/feats_v6", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    # 1. Create train_d5 slice if not already present (gives 5 full days for final refit!)
    if not os.path.exists("work/slices/train_d5_requests.parquet"):
        print("=== Building train_d5 time slice (t_cut=-5d) ===", flush=True)
        r5, t5 = build_time_slice(-5 * US_DAY, catalog)
        r5.write_parquet("work/slices/train_d5_requests.parquet")
        t5.write_parquet("work/slices/train_d5_targets.parquet")
        print(f"  [train_d5] reqs={r5.height:,} | targets={t5.height:,}", flush=True)

    # 2. Build v6 (v4 + EASE + Markov + RP3beta + BM25, max 200 cands/req -> ~175 features!) for all 5 slices
    for name, d, use_hcat in [
        ("val", 1, False),
        ("train_d2", 2, True),
        ("train_d3", 3, True),
        ("train_d4", 4, True),
        ("train_d5", 5, True),
    ]:
        out_path = f"work/feats_v6/{name}_feats.parquet"
        if os.path.exists(out_path):
            print(f"[{name}] v6 cached, skipping.", flush=True)
            continue

        print(f"\n=== Building v6 (24 sources: v4 + EASE + Markov + RP3beta + BM25) for {name} (t_cut=-{d}d) ===", flush=True)
        reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
        tgts = pl.read_parquet(f"work/slices/{name}_targets.parquet")

        c4_path = f"work/cands_v4/{name}_cands.parquet"
        if os.path.exists(c4_path):
            c4 = pl.read_parquet(c4_path)
        else:
            c4 = generate_candidates_v4(reqs, t_cut=-d * US_DAY, catalog=catalog, max_candidates=160, use_historical_catalog=use_hcat)
            os.makedirs("work/cands_v4", exist_ok=True)
            c4.write_parquet(c4_path)

        # Reuse EASE+Markov from v5 if available? Recompute cleanly with expanded EASE (top-2500!)
        em = compute_ease_and_markov(reqs, t_cut=-d * US_DAY, catalog=catalog, use_historical_catalog=use_hcat, ease_max_items=2500, ease_reg=250.0)
        c5 = merge_v4_with_ease_markov(c4, em, max_candidates=185)
        del c4, em
        gc.collect()

        rb = compute_rp3_bm25(reqs, t_cut=-d * US_DAY, catalog=catalog, use_historical_catalog=use_hcat)
        c6 = merge_v5_with_rp3_bm25(c5, rb, max_candidates=200)
        del c5, rb
        gc.collect()
        print(f"  Merged v6 cands: {c6.height:,} ({c6.height/reqs.height:.1f}/req)", flush=True)

        df = build_features_v4(c6, reqs, t_cut=-d * US_DAY, catalog=catalog, use_historical_catalog=use_hcat)
        df = add_ease_markov_derived(df)
        df = add_rp3_bm25_derived(df)
        df = df.join(
            tgts.with_columns(pl.lit(1, dtype=pl.Int8).alias("label")),
            left_on=["request_id", "item_id"],
            right_on=["request_id", "target_item_id"],
            how="left",
        ).with_columns(pl.col("label").fill_null(0))
        df.write_parquet(out_path)
        print(f"  Saved {out_path} ({len(df.columns)-3} features)", flush=True)
        del c6, df
        gc.collect()

    print(f"\nALL 5 v6 FEATURE SLICES READY in {time.time()-t0:.1f}s!", flush=True)
