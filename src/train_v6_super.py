import os
import json
import time
import gc
import numpy as np
import polars as pl
import lightgbm as lgb
import xgboost as xgb

from features_v4 import get_feature_cols, CAT_FEATURES
from train_v4_gpu import df_to_numpy_sorted, eval_scores, USER_HIST_PREFIXES

PURE_EXCLUDE = USER_HIST_PREFIXES + (
    "score_ease_u2i", "rk_ease_u2i", "sl_x_ease_u2i", "ease_u2i_", "z_ease_u2i",
    "score_rp3_u2i", "rk_rp3_u2i", "sl_x_rp3_u2i", "rp3_u2i_", "z_rp3_u2i",
    "score_bm25_u2i", "rk_bm25_u2i", "sl_x_bm25_u2i", "bm25_u2i_", "z_bm25_u2i",
)


def main():
    t0 = time.time()
    os.makedirs("work/models_v6", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    val_reqs = pl.read_parquet("work/slices/val_requests.parquet")
    val_tgts = pl.read_parquet("work/slices/val_targets.parquet")
    val_u_cnt = val_reqs.group_by("user_id").len().rename({"len": "u_reqs"})
    normal_rids = val_reqs.join(val_u_cnt, on="user_id").filter(pl.col("u_reqs") <= 6).select("request_id")
    val_tgts_norm = val_tgts.join(normal_rids, on="request_id", how="inner")

    # Build per-request user-balanced weights for ALL 5 slices
    req_weights_map = {}
    for name in ["val", "train_d2", "train_d3", "train_d4", "train_d5"]:
        reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
        u_c = reqs.group_by("user_id").len().rename({"len": "u_reqs"})
        rw = reqs.join(u_c, on="user_id").with_columns(
            (pl.lit(f"{name}_") + pl.col("request_id")).alias("pref_rid"),
            (1.0 / pl.col("u_reqs").cast(pl.Float32).sqrt()).alias("w"),
        )
        for r_id, w_val in zip(rw["pref_rid"].to_list(), rw["w"].to_list()):
            req_weights_map[r_id] = w_val

    cat_maps = {}
    for c in CAT_FEATURES:
        uniq = catalog[c].drop_nulls().unique().sort().to_list()
        cat_maps[c] = {v: i for i, v in enumerate(uniq)}

    # ==================================================================
    # PHASE 1: VALIDATION ON VAL (train_d2..d5 -> val)
    # ==================================================================
    train_dfs = []
    for name in ["train_d2", "train_d3", "train_d4", "train_d5"]:
        tdf = pl.read_parquet(f"work/feats_v6/{name}_feats.parquet")
        pos_reqs = tdf.filter(pl.col("label") == 1).select("request_id").unique()
        tdf_pos = tdf.join(pos_reqs, on="request_id", how="inner").with_columns(
            (pl.lit(f"{name}_") + pl.col("request_id")).alias("request_id")
        )
        train_dfs.append(tdf_pos)
        del tdf
    train_df = pl.concat(train_dfs, how="vertical")
    del train_dfs
    gc.collect()

    val_df = pl.read_parquet("work/feats_v6/val_feats.parquet")
    feat_cols = get_feature_cols(val_df)
    pure_feat_cols = [c for c in feat_cols if not c.startswith(PURE_EXCLUDE)]
    print(f"Total v6 features: {len(feat_cols)} (pure-i2i: {len(pure_feat_cols)}) | Train(4d): {train_df.height:,} | Val: {val_df.height:,}", flush=True)

    # Identify zero-prior-history requests in val for tuning pure_zero_w
    zero_prior_rids = (
        val_df.group_by("request_id")
        .agg(pl.col("u_mr_uniq_items").max().alias("max_u"))
        .filter(pl.col("max_u") <= 1)
        .select("request_id")
    )
    val_tgts_zp = val_tgts.join(zero_prior_rids, on="request_id", how="inner")

    X_tr, y_tr, g_tr, w_tr, _, _ = df_to_numpy_sorted(train_df, feat_cols, cat_maps, req_weights_map)
    del train_df
    gc.collect()
    w_tr_row = np.repeat(w_tr, g_tr).astype(np.float32)

    X_va, y_va, g_va, _, va_rids, va_items = df_to_numpy_sorted(val_df, feat_cols, cat_maps)
    del val_df
    gc.collect()

    preds = {}
    best_iters = {}
    pure_idx = [feat_cols.index(c) for c in pure_feat_cols]
    cat_idx = [feat_cols.index(c) for c in CAT_FEATURES]

    # M1 (GPU): XGB rank:ndcg
    print("\n=== PHASE 1 (VAL): M1 XGB rank:ndcg (RTX 5070 GPU) ===", flush=True)
    dtr_x = xgb.QuantileDMatrix(X_tr, label=y_tr.astype(np.float32), group=g_tr, weight=w_tr, max_bin=256)
    dva_x = xgb.QuantileDMatrix(X_va, label=y_va.astype(np.float32), group=g_va, ref=dtr_x, max_bin=256)
    p_xgb_ndcg = {
        "objective": "rank:ndcg", "eval_metric": "ndcg@10",
        "tree_method": "hist", "device": "cuda",
        "learning_rate": 0.03, "max_depth": 7, "min_child_weight": 50,
        "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 42,
    }
    m1 = xgb.train(p_xgb_ndcg, dtr_x, num_boost_round=1500, evals=[(dva_x, "val")], early_stopping_rounds=80, verbose_eval=100)
    best_iters["xgb_ndcg"] = int(m1.best_iteration)
    preds["xgb_ndcg"] = m1.predict(dva_x, iteration_range=(0, m1.best_iteration + 1)).astype(np.float32)
    eval_scores(va_rids, va_items, preds["xgb_ndcg"], val_tgts, "v6 M1 (GPU): XGB rank:ndcg")
    del m1
    gc.collect()

    # M2 (GPU): XGB rank:pairwise (reuses dtr_x, dva_x!)
    print("\n=== PHASE 1 (VAL): M2 XGB rank:pairwise (RTX 5070 GPU) ===", flush=True)
    p_xgb_pair = {
        "objective": "rank:pairwise", "eval_metric": "ndcg@10",
        "tree_method": "hist", "device": "cuda",
        "learning_rate": 0.04, "max_depth": 6, "min_child_weight": 50,
        "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 102,
    }
    m2 = xgb.train(p_xgb_pair, dtr_x, num_boost_round=1500, evals=[(dva_x, "val")], early_stopping_rounds=80, verbose_eval=100)
    best_iters["xgb_pair"] = int(m2.best_iteration)
    preds["xgb_pair"] = m2.predict(dva_x, iteration_range=(0, m2.best_iteration + 1)).astype(np.float32)
    eval_scores(va_rids, va_items, preds["xgb_pair"], val_tgts, "v6 M2 (GPU): XGB rank:pairwise")
    del dtr_x, dva_x, m2
    gc.collect()

    # M3 (GPU): XGB binary:logistic
    print("\n=== PHASE 1 (VAL): M3 XGB binary (RTX 5070 GPU) ===", flush=True)
    dtr_b = xgb.QuantileDMatrix(X_tr, label=y_tr.astype(np.float32), weight=w_tr_row, max_bin=256)
    dva_b = xgb.QuantileDMatrix(X_va, label=y_va.astype(np.float32), ref=dtr_b, max_bin=256)
    p_xgb_bin = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "tree_method": "hist", "device": "cuda",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 50,
        "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 202,
    }
    m3 = xgb.train(p_xgb_bin, dtr_b, num_boost_round=1500, evals=[(dva_b, "val")], early_stopping_rounds=80, verbose_eval=100)
    best_iters["xgb_bin"] = int(m3.best_iteration)
    p3 = m3.predict(dva_b, iteration_range=(0, m3.best_iteration + 1))
    preds["xgb_bin"] = np.log(np.clip(p3, 1e-6, 1 - 1e-6) / (1 - np.clip(p3, 1e-6, 1 - 1e-6))).astype(np.float32)
    eval_scores(va_rids, va_items, preds["xgb_bin"], val_tgts, "v6 M3 (GPU): XGB binary")
    del dtr_b, dva_b, m3
    gc.collect()

    # M_PURE (GPU): Dedicated Pure-i2i XGB (now with RP3beta i2i/ses + BM25 i2i + EASE i2i!)
    print("\n=== PHASE 1 (VAL): M_PURE XGB rank:ndcg (RTX 5070 GPU) ===", flush=True)
    dtr_p = xgb.QuantileDMatrix(X_tr[:, pure_idx], label=y_tr.astype(np.float32), group=g_tr, weight=w_tr, max_bin=256)
    dva_p = xgb.QuantileDMatrix(X_va[:, pure_idx], label=y_va.astype(np.float32), group=g_va, ref=dtr_p, max_bin=256)
    p_xgb_pure = {
        "objective": "rank:ndcg", "eval_metric": "ndcg@10",
        "tree_method": "hist", "device": "cuda",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 50,
        "subsample": 0.8, "colsample_bytree": 0.60, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 42,
    }
    mp = xgb.train(p_xgb_pure, dtr_p, num_boost_round=1200, evals=[(dva_p, "val")], early_stopping_rounds=60, verbose_eval=100)
    best_iters["xgb_pure_i2i"] = int(mp.best_iteration)
    p_pure_va = mp.predict(dva_p, iteration_range=(0, mp.best_iteration + 1)).astype(np.float32)
    del dtr_p, dva_p, mp
    gc.collect()

    # M4 (CPU 4t): LightGBM LambdaRank
    print("\n=== PHASE 1 (VAL): M4 LGBM LambdaRank (CPU 4t) ===", flush=True)
    dtr_l = lgb.Dataset(X_tr, label=y_tr, group=g_tr, weight=w_tr_row, feature_name=feat_cols, categorical_feature=cat_idx, free_raw_data=False)
    dva_l = lgb.Dataset(X_va, label=y_va, group=g_va, feature_name=feat_cols, categorical_feature=cat_idx, reference=dtr_l, free_raw_data=False)
    p_lgb_rank = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
        "lambdarank_truncation_level": 15, "learning_rate": 0.03, "num_leaves": 63,
        "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.50,
        "reg_alpha": 2.0, "reg_lambda": 25.0, "cat_smooth": 50.0, "max_cat_to_onehot": 4,
        "n_jobs": 4, "verbose": -1, "seed": 42,
    }
    m4 = lgb.train(p_lgb_rank, dtr_l, num_boost_round=1000, valid_sets=[dva_l], callbacks=[lgb.early_stopping(60), lgb.log_evaluation(100)])
    best_iters["lgb_rank"] = int(m4.best_iteration)
    preds["lgb_rank"] = m4.predict(X_va, num_iteration=m4.best_iteration, num_threads=4).astype(np.float32)
    eval_scores(va_rids, va_items, preds["lgb_rank"], val_tgts, "v6 M4 (CPU): LGBM LambdaRank")
    del m4
    gc.collect()

    # M5 (CPU 4t): LightGBM ExtraTrees LambdaRank (reuses dtr_l, dva_l!)
    print("\n=== PHASE 1 (VAL): M5 LGBM ExtraTrees LambdaRank (CPU 4t) ===", flush=True)
    p_lgb_et = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
        "lambdarank_truncation_level": 15, "extra_trees": True, "learning_rate": 0.04, "num_leaves": 95,
        "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.50,
        "reg_alpha": 2.0, "reg_lambda": 30.0, "cat_smooth": 50.0, "max_cat_to_onehot": 4,
        "n_jobs": 4, "verbose": -1, "seed": 202,
    }
    m5 = lgb.train(p_lgb_et, dtr_l, num_boost_round=1000, valid_sets=[dva_l], callbacks=[lgb.early_stopping(60), lgb.log_evaluation(100)])
    best_iters["lgb_et"] = int(m5.best_iteration)
    preds["lgb_et"] = m5.predict(X_va, num_iteration=m5.best_iteration, num_threads=4).astype(np.float32)
    eval_scores(va_rids, va_items, preds["lgb_et"], val_tgts, "v6 M5 (CPU): LGBM ExtraTrees")
    del dtr_l, dva_l, m5, X_tr, y_tr, g_tr, w_tr, w_tr_row, X_va, y_va, g_va
    gc.collect()

    # Evaluate Phase 1 blend on ALL VAL & NORMAL USERS
    val_preds = pl.DataFrame({"request_id": va_rids, "item_id": va_items, "p_pure": p_pure_va, **preds})
    val_preds.write_parquet("work/models_v6/val_preds.parquet")

    m_cols = ["xgb_ndcg", "xgb_pair", "xgb_bin", "lgb_rank", "lgb_et"]
    val_norm = val_preds.with_columns([
        ((pl.col(c) - pl.col(c).mean().over("request_id")) / (pl.col(c).std().over("request_id") + 1e-6)).alias(f"{c}_z")
        for c in m_cols + ["p_pure"]
    ])
    Z = np.column_stack([val_norm[f"{c}_z"].to_numpy() for c in m_cols])
    norm_series = normal_rids["request_id"]

    print("\n=== PHASE 1 v6 BLEND SEARCH (ALL & NORMAL USERS) ===", flush=True)
    grid = [
        (0.40, 0.05, 0.20, 0.25, 0.10),
        (0.45, 0.00, 0.20, 0.25, 0.10),
        (0.40, 0.10, 0.15, 0.25, 0.10),
        (0.35, 0.10, 0.20, 0.25, 0.10),
        (0.45, 0.05, 0.20, 0.20, 0.10),
        (0.50, 0.00, 0.20, 0.20, 0.10),
        (0.40, 0.00, 0.25, 0.25, 0.10),
        (0.35, 0.05, 0.20, 0.25, 0.15),
    ]
    best_norm, best_all, best_w = -1.0, -1.0, grid[0]
    for w in grid:
        b = Z @ np.array(w, dtype=np.float32)
        ra = eval_scores(va_rids, va_items, b, val_tgts, f"ALL  {w}")
        df_n = pl.DataFrame({"request_id": va_rids, "item_id": va_items, "s": b}).filter(pl.col("request_id").is_in(norm_series.implode()))
        rn = eval_scores(df_n["request_id"].to_numpy(), df_n["item_id"].to_numpy(), df_n["s"].to_numpy(), val_tgts_norm, f"NORM {w}")
        if rn["ndcg@10"] > best_norm:
            best_norm, best_all, best_w = rn["ndcg@10"], ra["ndcg@10"], w

    # Tune pure_zero_w on real zero-prior-history val segment
    b_best = Z @ np.array(best_w, dtype=np.float32)
    zp_df = (
        pl.DataFrame({"request_id": va_rids, "item_id": va_items, "gen": b_best, "pure_z": val_norm["p_pure_z"].to_numpy()})
        .join(zero_prior_rids, on="request_id", how="inner")
    )
    best_zp_s, best_pure_w = -1.0, 0.25
    print("\n=== TUNING pure_zero_w ON ZERO-PRIOR-HISTORY SEGMENT ===", flush=True)
    for pw in [0.0, 0.15, 0.25, 0.35, 0.50]:
        s_zp = zp_df["gen"].to_numpy() * (1.0 - pw) + zp_df["pure_z"].to_numpy() * pw
        rz = eval_scores(zp_df["request_id"].to_numpy(), zp_df["item_id"].to_numpy(), s_zp, val_tgts_zp, f"ZeroPrior pw={pw:.2f}")
        if rz["ndcg@10"] > best_zp_s:
            best_zp_s, best_pure_w = rz["ndcg@10"], pw

    print(f"\nPHASE 1 BEST v6: w={best_w} | pure_zero_w={best_pure_w} | ALL={best_all:.5f} | NORM={best_norm:.5f}", flush=True)
    del val_preds, val_norm, Z, zp_df
    gc.collect()

    # ==================================================================
    # PHASE 2: FULL 5-DAY REFIT (val + train_d2..d5 = ~18.5M rows!)
    # ==================================================================
    print("\n=== PHASE 2: FULL 5-DAY REFIT (val + train_d2..d5!) ===", flush=True)
    full_parts = []
    for name in ["val", "train_d2", "train_d3", "train_d4", "train_d5"]:
        df_s = pl.read_parquet(f"work/feats_v6/{name}_feats.parquet")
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
    print(f"  Full 5-day train rows: {full_df.height:,}", flush=True)

    X_f, y_f, g_f, w_f, _, _ = df_to_numpy_sorted(full_df, feat_cols, cat_maps, req_weights_map)
    del full_df
    gc.collect()
    w_f_row = np.repeat(w_f, g_f).astype(np.float32)

    refit_iters = {k: max(50, int(round(v * 1.05))) for k, v in best_iters.items()}
    print(f"  Refit iterations: {refit_iters}", flush=True)

    # Refit M1 & M2 (GPU)
    d_fx = xgb.QuantileDMatrix(X_f, label=y_f.astype(np.float32), group=g_f, weight=w_f, max_bin=256)
    m1_f = xgb.train(p_xgb_ndcg, d_fx, num_boost_round=refit_iters["xgb_ndcg"])
    m1_f.save_model("work/models_v6/xgb_ndcg.json")
    del m1_f
    gc.collect()
    print("  Refitted M1 XGB rank:ndcg saved.", flush=True)

    if best_w[1] > 0:
        m2_f = xgb.train(p_xgb_pair, d_fx, num_boost_round=refit_iters["xgb_pair"])
        m2_f.save_model("work/models_v6/xgb_pair.json")
        del m2_f
        gc.collect()
        print("  Refitted M2 XGB rank:pairwise saved.", flush=True)
    del d_fx
    gc.collect()

    # Refit M3 (GPU)
    d_fb = xgb.QuantileDMatrix(X_f, label=y_f.astype(np.float32), weight=w_f_row, max_bin=256)
    m3_f = xgb.train(p_xgb_bin, d_fb, num_boost_round=refit_iters["xgb_bin"])
    m3_f.save_model("work/models_v6/xgb_bin.json")
    del d_fb, m3_f
    gc.collect()
    print("  Refitted M3 XGB binary saved.", flush=True)

    # Refit M_PURE (GPU)
    if best_pure_w > 0:
        d_fp = xgb.QuantileDMatrix(X_f[:, pure_idx], label=y_f.astype(np.float32), group=g_f, weight=w_f, max_bin=256)
        mp_f = xgb.train(p_xgb_pure, d_fp, num_boost_round=refit_iters["xgb_pure_i2i"])
        mp_f.save_model("work/models_v6/xgb_pure_i2i.json")
        del d_fp, mp_f
        gc.collect()
        print("  Refitted M_PURE XGB Pure-i2i saved.", flush=True)

    # Refit M4 & M5 (CPU 4t)
    d_fl = lgb.Dataset(X_f, label=y_f, group=g_f, weight=w_f_row, feature_name=feat_cols, categorical_feature=cat_idx, free_raw_data=False)
    m4_f = lgb.train(p_lgb_rank, d_fl, num_boost_round=refit_iters["lgb_rank"])
    m4_f.save_model("work/models_v6/lgb_rank.txt")
    del m4_f
    gc.collect()
    print("  Refitted M4 LGBM LambdaRank saved.", flush=True)

    m5_f = lgb.train(p_lgb_et, d_fl, num_boost_round=refit_iters["lgb_et"])
    m5_f.save_model("work/models_v6/lgb_et.txt")
    del d_fl, m5_f
    gc.collect()
    print("  Refitted M5 LGBM ExtraTrees saved.", flush=True)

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
                "weights": list(best_w),
                "pure_zero_prior_w": best_pure_w,
                "val_all_ndcg@10": best_all,
                "val_norm_ndcg@10": best_norm,
            },
            f,
            indent=2,
        )

    print(f"\nALL v6 FULL 5-DAY REFIT MODELS READY in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
