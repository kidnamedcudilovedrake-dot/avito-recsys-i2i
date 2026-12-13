import os
import json
import time
import gc
import argparse
import numpy as np
import polars as pl
import lightgbm as lgb
import xgboost as xgb

from candidates_v4 import generate_candidates_v4
from ease_markov import compute_ease_and_markov, merge_v4_with_ease_markov
from rp3_bm25 import compute_rp3_bm25, merge_v5_with_rp3_bm25, add_rp3_bm25_derived
from features_v4 import build_features_v4, CAT_FEATURES
from build_v5_data import add_ease_markov_derived
from predict_test import fill_missing_up_to_10, format_and_save_csv, verify_submission


def score_and_top10_v6(
    feats_df: pl.DataFrame,
    xgb_models: dict,
    lgb_models: dict,
    pure_model: xgb.Booster | None,
    model_names: list[str],
    weights: list[float],
    pure_zero_w: float,
    feat_cols: list[str],
    pure_feat_cols: list[str],
    cat_maps: dict,
    num_threads: int = 4,
) -> pl.DataFrame:
    exprs = [
        pl.col(c).replace_strict(cat_maps[c], default=-1).cast(pl.Int32).alias(c)
        for c in CAT_FEATURES
    ]
    df_enc = feats_df.with_columns(exprs)

    n_rows = df_enc.height
    active_names, active_weights = [], []
    for name, w in zip(model_names, weights):
        if w > 0:
            active_names.append(name)
            active_weights.append(w)

    pred_cols = {name: np.empty(n_rows, dtype=np.float32) for name in active_names}
    cols_to_norm = list(active_names)
    has_pure = pure_model is not None and pure_zero_w > 0
    pure_idx = [feat_cols.index(c) for c in pure_feat_cols] if has_pure else []
    if has_pure:
        pred_cols["p_pure"] = np.empty(n_rows, dtype=np.float32)
        cols_to_norm.append("p_pure")

    batch_size = 2_000_000
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        sub = df_enc.slice(start, end - start)
        X_b = np.empty((end - start, len(feat_cols)), dtype=np.float32)
        for j, c in enumerate(feat_cols):
            X_b[:, j] = sub[c].to_numpy().astype(np.float32, copy=False)

        dmat = xgb.DMatrix(X_b)
        for name in active_names:
            if name in xgb_models:
                p = xgb_models[name].predict(dmat).astype(np.float32)
                if name == "xgb_bin":
                    p = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32)
                pred_cols[name][start:end] = p
        del dmat

        if has_pure:
            dmat_p = xgb.DMatrix(X_b[:, pure_idx])
            pred_cols["p_pure"][start:end] = pure_model.predict(dmat_p).astype(np.float32)
            del dmat_p

        for name in active_names:
            if name in lgb_models:
                pred_cols[name][start:end] = lgb_models[name].predict(X_b, num_threads=num_threads).astype(np.float32)

        del X_b, sub
        gc.collect()

    del df_enc
    gc.collect()

    pred_df = pl.DataFrame({
        "request_id": feats_df["request_id"],
        "item_id": feats_df["item_id"],
        "u_mr_uniq_items": feats_df["u_mr_uniq_items"],
        **pred_cols,
    })

    z_exprs = [
        ((pl.col(c) - pl.col(c).mean().over("request_id")) / (pl.col(c).std().over("request_id") + 1e-6)).alias(f"{c}_z")
        for c in cols_to_norm
    ]
    pred_df = pred_df.with_columns(z_exprs)

    blend_expr = pl.lit(0.0, dtype=pl.Float32)
    for c, w in zip(active_names, active_weights):
        blend_expr = blend_expr + pl.col(f"{c}_z") * pl.lit(float(w), dtype=pl.Float32)

    pred_df = pred_df.with_columns(blend_expr.alias("gen_blend"))
    if pure_model is not None and pure_zero_w > 0:
        pred_df = pred_df.with_columns(
            pl.when(pl.col("u_mr_uniq_items") <= 1)
            .then(pl.col("gen_blend") * (1.0 - pure_zero_w) + pl.col("p_pure_z") * pure_zero_w)
            .otherwise(pl.col("gen_blend"))
            .alias("final_score")
        )
    else:
        pred_df = pred_df.with_columns(pl.col("gen_blend").alias("final_score"))

    top10 = (
        pred_df.sort(["request_id", "final_score"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .head(10)
        .select(["request_id", "item_id"])
    )
    return top10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-test", action="store_true", help="Generate only answer.csv for requests.parquet")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for LightGBM")
    args = parser.parse_args()

    t0 = time.time()
    catalog = pl.read_parquet("data/catalog.parquet")
    req_test = pl.read_parquet("data/requests.parquet")

    with open("work/models_v6/meta.json") as f:
        meta = json.load(f)
    with open("work/models_v6/blend.json") as f:
        blend_cfg = json.load(f)

    feat_cols = meta["feat_cols"]
    pure_feat_cols = meta["pure_feat_cols"]
    cat_maps = {k: {int(kk): vv for kk, vv in v.items()} for k, v in meta["cat_maps"].items()}
    model_names = blend_cfg["models"]
    weights = blend_cfg["weights"]
    pure_zero_w = float(blend_cfg.get("pure_zero_prior_w", 0.25))

    xgb_models = {}
    for k, path in [
        ("xgb_ndcg", "work/models_v6/xgb_ndcg.json"),
        ("xgb_pair", "work/models_v6/xgb_pair.json"),
        ("xgb_bin", "work/models_v6/xgb_bin.json"),
    ]:
        if k in model_names and weights[model_names.index(k)] > 0 and os.path.exists(path):
            b = xgb.Booster()
            b.load_model(path)
            b.set_param({"device": "cuda"})
            xgb_models[k] = b

    pure_model = None
    if pure_zero_w > 0 and os.path.exists("work/models_v6/xgb_pure_i2i.json"):
        pure_model = xgb.Booster()
        pure_model.load_model("work/models_v6/xgb_pure_i2i.json")
        pure_model.set_param({"device": "cuda"})

    lgb_models = {}
    for k, path in [
        ("lgb_rank", "work/models_v6/lgb_rank.txt"),
        ("lgb_et", "work/models_v6/lgb_et.txt"),
    ]:
        if k in model_names and weights[model_names.index(k)] > 0 and os.path.exists(path):
            lgb_models[k] = lgb.Booster(model_file=path)

    print(f"Loaded v6 (24 sources + 5-day refit) | weights={weights} | pure_zero_w={pure_zero_w}", flush=True)

    def run_chunk(sub_req: pl.DataFrame) -> pl.DataFrame:
        c4 = generate_candidates_v4(sub_req, t_cut=0, catalog=catalog, max_candidates=160, use_historical_catalog=False)
        em = compute_ease_and_markov(sub_req, t_cut=0, catalog=catalog, use_historical_catalog=False, ease_max_items=2500, ease_reg=250.0)
        c5 = merge_v4_with_ease_markov(c4, em, max_candidates=185)
        del c4, em
        gc.collect()
        rb = compute_rp3_bm25(sub_req, t_cut=0, catalog=catalog, use_historical_catalog=False)
        c6 = merge_v5_with_rp3_bm25(c5, rb, max_candidates=200)
        del c5, rb
        gc.collect()
        feats = build_features_v4(c6, sub_req, t_cut=0, catalog=catalog, use_historical_catalog=False)
        feats = add_ease_markov_derived(feats)
        feats = add_rp3_bm25_derived(feats)
        top10 = score_and_top10_v6(
            feats, xgb_models, lgb_models, pure_model,
            model_names, weights, pure_zero_w, feat_cols, pure_feat_cols, cat_maps, num_threads=args.threads,
        )
        del c6, feats
        gc.collect()
        return top10

    if args.only_test:
        print(f"\nProcessing requests.parquet ({req_test.height:,} rows)...", flush=True)
        top10 = run_chunk(req_test)
        top10 = fill_missing_up_to_10(top10, req_test, catalog)
        sub_test = format_and_save_csv(top10, req_test, "answer.csv")
        verify_submission(sub_test, req_test, catalog, name="answer.csv")
        assert os.path.getsize("answer.csv") <= 5 * 1024 * 1024, "answer.csv exceeds 5 MB limit!"
        print(f"\nDONE v6 answer.csv in {time.time()-t0:.1f}s!", flush=True)
        return

    req_extra = pl.read_parquet("data/requests_extra.parquet")
    req_extra_mc = req_extra.join(
        catalog.select(["item_id", "microcat_id", "region_id", "location_id"]).rename({"item_id": "anchor_item_id"}),
        on="anchor_item_id",
        how="left",
    )
    mc_counts = req_extra_mc.group_by("microcat_id").len().sort("len", descending=True)

    chunks, cur_mcs, cur_n = [], [], 0
    for mc, cnt in mc_counts.iter_rows():
        if cur_n > 0 and cur_n + cnt > 75000:
            chunks.append(cur_mcs)
            cur_mcs, cur_n = [mc], cnt
        else:
            cur_mcs.append(mc)
            cur_n += cnt
    if cur_mcs:
        chunks.append(cur_mcs)

    print(f"\nProcessing requests_extra ({req_extra.height:,} rows) in {len(chunks)} chunks...", flush=True)
    all_top10 = []
    for idx, mc_list in enumerate(chunks, 1):
        tc = time.time()
        sub_req = req_extra_mc.filter(pl.col("microcat_id").is_in(mc_list))
        print(f"\n--- Chunk {idx}/{len(chunks)}: {sub_req.height:,} requests ({len(mc_list)} microcats) ---", flush=True)
        all_top10.append(run_chunk(sub_req))
        print(f"  Chunk {idx} finished in {time.time()-tc:.1f}s", flush=True)

    full_top10 = pl.concat(all_top10, how="vertical")
    full_top10 = fill_missing_up_to_10(full_top10, req_extra, catalog)

    sub_extra = format_and_save_csv(full_top10, req_extra, "answer_extra.csv")
    test_top10 = full_top10.join(req_test.select(["request_id"]), on="request_id", how="inner")
    sub_test = format_and_save_csv(test_top10, req_test, "answer.csv")

    verify_submission(sub_test, req_test, catalog, name="answer.csv")
    verify_submission(sub_extra, req_extra, catalog, name="answer_extra.csv")
    assert os.path.getsize("answer.csv") <= 5 * 1024 * 1024, "answer.csv exceeds 5 MB limit!"
    print(f"\nALL v6 DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
