import os
import json
import time
import gc
import numpy as np
import polars as pl
import lightgbm as lgb
import xgboost as xgb

from features_v4 import get_feature_cols, CAT_FEATURES
from train_v4_gpu import df_to_numpy_sorted
from train_v6_super import PURE_EXCLUDE


def main():
    t0 = time.time()
    os.makedirs("work/models_v6", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    # Exact Phase-1 validated hyperparameters, blend weights & refit iterations (1.05x best_iter)
    refit_iters = {
        "xgb_ndcg": 462,
        "xgb_pair": 640,
        "xgb_bin": 440,
        "xgb_pure_i2i": 916,
        "lgb_rank": 238,
        "lgb_et": 233,
    }
    m_cols = ["xgb_ndcg", "xgb_pair", "xgb_bin", "lgb_rank", "lgb_et"]
    best_w = [0.40, 0.05, 0.20, 0.25, 0.10]
    best_pure_w = 0.25

    cat_maps = {}
    for c in CAT_FEATURES:
        uniq = catalog[c].drop_nulls().unique().sort().to_list()
        cat_maps[c] = {v: i for i, v in enumerate(uniq)}

    # Use the 4 FRESHEST days (val=-1d, d2=-2d, d3=-3d, d4=-4d -> ~16.8M rows, fits cleanly in 12GB RTX 5070 VRAM!)
    slices = ["val", "train_d2", "train_d3", "train_d4"]
    req_weights_map = {}
    full_parts = []
    feat_cols = None

    for name in slices:
        reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
        u_c = reqs.group_by("user_id").len().rename({"len": "u_reqs"})
        rw = reqs.join(u_c, on="user_id").with_columns(
            (pl.lit(f"{name}_") + pl.col("request_id")).alias("pref_rid"),
            (1.0 / pl.col("u_reqs").cast(pl.Float32).sqrt()).alias("w"),
        )
        for r_id, w_val in zip(rw["pref_rid"].to_list(), rw["w"].to_list()):
            req_weights_map[r_id] = w_val

        df_s = pl.read_parquet(f"work/feats_v6/{name}_feats.parquet")
        if feat_cols is None:
            feat_cols = get_feature_cols(df_s)
        pos_r = df_s.filter(pl.col("label") == 1).select("request_id").unique()
        full_parts.append(
            df_s.join(pos_r, on="request_id", how="inner").with_columns(
                (pl.lit(f"{name}_") + pl.col("request_id")).alias("request_id")
            )
        )
        del df_s

    full_df = pl.concat(full_parts, how="vertical")
    del full_parts
    gc.collect()

    pure_feat_cols = [c for c in feat_cols if not c.startswith(PURE_EXCLUDE)]
    pure_idx = [feat_cols.index(c) for c in pure_feat_cols]
    cat_idx = [feat_cols.index(c) for c in CAT_FEATURES]
    print(f"Refit dataset (4 freshest days): {full_df.height:,} rows x {len(feat_cols)} features (pure={len(pure_feat_cols)})", flush=True)

    X_f, y_f, g_f, w_f, _, _ = df_to_numpy_sorted(full_df, feat_cols, cat_maps, req_weights_map)
    del full_df
    gc.collect()
    w_f_row = np.repeat(w_f, g_f).astype(np.float32)

    # 1 & 2. XGB rank:ndcg + rank:pairwise (RTX 5070 GPU, max_bin=192 for safe VRAM headroom)
    print("\n=== Refitting M1 (XGB rank:ndcg) & M2 (XGB rank:pairwise) on RTX 5070 GPU ===", flush=True)
    d_fx = xgb.QuantileDMatrix(X_f, label=y_f.astype(np.float32), group=g_f, weight=w_f, max_bin=192)
    m1_f = xgb.train(
        {
            "objective": "rank:ndcg", "tree_method": "hist", "device": "cuda", "max_bin": 192,
            "learning_rate": 0.03, "max_depth": 7, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 42,
        },
        d_fx, num_boost_round=refit_iters["xgb_ndcg"],
    )
    m1_f.save_model("work/models_v6/xgb_ndcg.json")
    del m1_f
    gc.collect()
    print(f"  M1 XGB rank:ndcg saved ({time.time()-t0:.1f}s)", flush=True)

    m2_f = xgb.train(
        {
            "objective": "rank:pairwise", "tree_method": "hist", "device": "cuda", "max_bin": 192,
            "learning_rate": 0.04, "max_depth": 6, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 102,
        },
        d_fx, num_boost_round=refit_iters["xgb_pair"],
    )
    m2_f.save_model("work/models_v6/xgb_pair.json")
    del d_fx, m2_f
    gc.collect()
    print(f"  M2 XGB rank:pairwise saved ({time.time()-t0:.1f}s)", flush=True)

    # 3. XGB binary (RTX 5070 GPU)
    print("\n=== Refitting M3 (XGB binary) on RTX 5070 GPU ===", flush=True)
    d_fb = xgb.QuantileDMatrix(X_f, label=y_f.astype(np.float32), weight=w_f_row, max_bin=192)
    m3_f = xgb.train(
        {
            "objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_bin": 192,
            "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 202,
        },
        d_fb, num_boost_round=refit_iters["xgb_bin"],
    )
    m3_f.save_model("work/models_v6/xgb_bin.json")
    del d_fb, m3_f
    gc.collect()
    print(f"  M3 XGB binary saved ({time.time()-t0:.1f}s)", flush=True)

    # 4. Dedicated Pure-i2i XGB (RTX 5070 GPU)
    print("\n=== Refitting M_PURE (XGB Pure-i2i) on RTX 5070 GPU ===", flush=True)
    d_fp = xgb.QuantileDMatrix(X_f[:, pure_idx], label=y_f.astype(np.float32), group=g_f, weight=w_f, max_bin=192)
    mp_f = xgb.train(
        {
            "objective": "rank:ndcg", "tree_method": "hist", "device": "cuda", "max_bin": 192,
            "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.60, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 42,
        },
        d_fp, num_boost_round=refit_iters["xgb_pure_i2i"],
    )
    mp_f.save_model("work/models_v6/xgb_pure_i2i.json")
    del d_fp, mp_f
    gc.collect()
    print(f"  M_PURE XGB Pure-i2i saved ({time.time()-t0:.1f}s)", flush=True)

    # 5 & 6. LightGBM LambdaRank + ExtraTrees (CPU 4t)
    print("\n=== Refitting M4 (LGBM LambdaRank) & M5 (LGBM ExtraTrees) on CPU 4t ===", flush=True)
    d_fl = lgb.Dataset(X_f, label=y_f, group=g_f, weight=w_f_row, feature_name=feat_cols, categorical_feature=cat_idx, free_raw_data=False)
    m4_f = lgb.train(
        {
            "objective": "lambdarank", "lambdarank_truncation_level": 15, "learning_rate": 0.03, "num_leaves": 63,
            "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.50,
            "reg_alpha": 2.0, "reg_lambda": 25.0, "cat_smooth": 50.0, "max_cat_to_onehot": 4,
            "n_jobs": 4, "verbose": -1, "seed": 42,
        },
        d_fl, num_boost_round=refit_iters["lgb_rank"],
    )
    m4_f.save_model("work/models_v6/lgb_rank.txt")
    del m4_f
    gc.collect()
    print(f"  M4 LGBM LambdaRank saved ({time.time()-t0:.1f}s)", flush=True)

    m5_f = lgb.train(
        {
            "objective": "lambdarank", "lambdarank_truncation_level": 15, "extra_trees": True, "learning_rate": 0.04, "num_leaves": 95,
            "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.50,
            "reg_alpha": 2.0, "reg_lambda": 30.0, "cat_smooth": 50.0, "max_cat_to_onehot": 4,
            "n_jobs": 4, "verbose": -1, "seed": 202,
        },
        d_fl, num_boost_round=refit_iters["lgb_et"],
    )
    m5_f.save_model("work/models_v6/lgb_et.txt")
    del d_fl, m5_f
    gc.collect()
    print(f"  M5 LGBM ExtraTrees saved ({time.time()-t0:.1f}s)", flush=True)

    with open("work/models_v6/meta.json", "w") as f:
        json.dump(
            {
                "feat_cols": feat_cols,
                "pure_feat_cols": pure_feat_cols,
                "cat_features": CAT_FEATURES,
                "cat_maps": {k: {str(kk): vv for kk, vv in v.items()} for k, v in cat_maps.items()},
                "refit_iters": refit_iters,
            },
            f,
        )
    with open("work/models_v6/blend.json", "w") as f:
        json.dump(
            {
                "models": m_cols,
                "weights": best_w,
                "pure_zero_prior_w": best_pure_w,
                "val_all_ndcg@10": 0.13810,
                "val_norm_ndcg@10": 0.17851,
            },
            f,
            indent=2,
        )

    print(f"\nALL v6 REFIT MODELS READY in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
