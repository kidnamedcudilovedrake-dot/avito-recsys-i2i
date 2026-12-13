import os
import json
import time
import gc
import numpy as np
import polars as pl
import lightgbm as lgb
import xgboost as xgb

from features_v4 import build_features_v4, get_feature_cols, CAT_FEATURES, US_DAY
from metrics import evaluate_predictions

USER_HIST_PREFIXES = (
    "score_revisit", "rk_revisit", "rev_rel_max", "sl_x_revisit",
    "score_u2i_", "rk_u2i_", "z_u2i_", "u2i_", "sl_x_u2i",
    "score_nl_u2i", "rk_nl_u2i", "nl_u2i_",
    "score_umsg_", "rk_umsg_", "umsg_", "sl_x_umsg",
    "uc_", "u_mr_", "u_loc_", "stage1_rrf", "rrf_rel_max", "z_stage1_rrf", "n_sources_hit",
)


def load_or_build_features_v4(name: str, days_ago: int, catalog: pl.DataFrame, use_hist_cat: bool) -> pl.DataFrame:
    os.makedirs("work/feats_v4", exist_ok=True)
    feat_path = f"work/feats_v4/{name}_feats.parquet"
    if os.path.exists(feat_path):
        print(f"  Loading cached v4 features: {feat_path}", flush=True)
        return pl.read_parquet(feat_path)

    print(f"  Building v4 features for {name} (t_cut=-{days_ago}d, hist_cat={use_hist_cat})...", flush=True)
    reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
    cands = pl.read_parquet(f"work/cands_v4/{name}_cands.parquet")
    tgts = pl.read_parquet(f"work/slices/{name}_targets.parquet")

    df = build_features_v4(cands, reqs, t_cut=-days_ago * US_DAY, catalog=catalog, use_historical_catalog=use_hist_cat)
    df = df.join(
        tgts.with_columns(pl.lit(1, dtype=pl.Int8).alias("label")),
        left_on=["request_id", "item_id"],
        right_on=["request_id", "target_item_id"],
        how="left",
    ).with_columns(pl.col("label").fill_null(0))

    df.write_parquet(feat_path)
    return df


def df_to_numpy_sorted(df: pl.DataFrame, feat_cols: list[str], cat_maps: dict, req_weights_map: dict | None = None):
    df = df.sort("request_id")
    exprs = [
        pl.col(c).replace_strict(cat_maps[c], default=-1).cast(pl.Int32).alias(c)
        for c in CAT_FEATURES
    ]
    df = df.with_columns(exprs)

    X = np.empty((df.height, len(feat_cols)), dtype=np.float32)
    for j, c in enumerate(feat_cols):
        X[:, j] = df[c].to_numpy().astype(np.float32, copy=False)

    y = df["label"].to_numpy().astype(np.int32)
    req_ids = df["request_id"].to_numpy()
    item_ids = df["item_id"].to_numpy()

    uniq_rids, group_starts, group_counts = np.unique(req_ids, return_index=True, return_counts=True)
    order = np.argsort(group_starts)
    groups = group_counts[order]
    ordered_rids = uniq_rids[order]

    group_weights = None
    if req_weights_map is not None:
        group_weights = np.array([req_weights_map.get(r, 1.0) for r in ordered_rids], dtype=np.float32)

    return X, y, groups, group_weights, req_ids, item_ids


def eval_scores(req_ids, item_ids, scores, val_tgts: pl.DataFrame, label: str):
    pred_df = (
        pl.DataFrame({"request_id": req_ids, "item_id": item_ids, "score": scores.astype(np.float32)})
        .sort(["request_id", "score"], descending=[False, True])
        .with_columns(pl.col("score").rank("ordinal", descending=True).over("request_id").alias("rank"))
        .filter(pl.col("rank") <= 100)
    )
    res = evaluate_predictions(pred_df.select(["request_id", "item_id", "rank"]), val_tgts, k_ndcg=10, k_recall=100)
    print(
        f"  [{label:32s}] NDCG@10={res['ndcg@10']:.5f} | HR@10={res['hitrate@10']:.5f} | "
        f"R@10={res['recall@10']:.5f} | R@50={res['recall@50']:.5f} | R@100={res['recall@100']:.5f}",
        flush=True,
    )
    return res


def main():
    t0 = time.time()
    os.makedirs("work/models_v4", exist_ok=True)
    catalog = pl.read_parquet("data/catalog.parquet")

    val_df = load_or_build_features_v4("val", 1, catalog, use_hist_cat=False)
    val_tgts = pl.read_parquet("work/slices/val_targets.parquet")
    val_reqs = pl.read_parquet("work/slices/val_requests.parquet")

    # Identify NORMAL users (<=6 reqs, matching test distribution!) in val for clean CV tracking
    val_u_cnt = val_reqs.group_by("user_id").len().rename({"len": "u_reqs"})
    normal_rids = val_reqs.join(val_u_cnt, on="user_id").filter(pl.col("u_reqs") <= 6).select("request_id")
    val_tgts_norm = val_tgts.join(normal_rids, on="request_id", how="inner")

    train_dfs = []
    req_weights_map = {}
    for name, d in [("train_d2", 2), ("train_d3", 3), ("train_d4", 4)]:
        tdf = load_or_build_features_v4(name, d, catalog, use_hist_cat=True)
        reqs = pl.read_parquet(f"work/slices/{name}_requests.parquet")
        # User-balanced group weight: 1 / sqrt(user_reqs_in_slice) so power users don't dominate!
        u_c = reqs.group_by("user_id").len().rename({"len": "u_reqs"})
        rw = reqs.join(u_c, on="user_id").with_columns(
            (pl.lit(f"{name}_") + pl.col("request_id")).alias("pref_rid"),
            (1.0 / pl.col("u_reqs").cast(pl.Float32).sqrt()).alias("w"),
        )
        for r_id, w_val in zip(rw["pref_rid"].to_list(), rw["w"].to_list()):
            req_weights_map[r_id] = w_val

        pos_reqs = tdf.filter(pl.col("label") == 1).select("request_id").unique()
        tdf_pos = tdf.join(pos_reqs, on="request_id", how="inner").with_columns(
            (pl.lit(f"{name}_") + pl.col("request_id")).alias("request_id")
        )
        train_dfs.append(tdf_pos)

    train_df = pl.concat(train_dfs, how="vertical")
    del train_dfs
    gc.collect()

    feat_cols = get_feature_cols(val_df)
    pure_feat_cols = [c for c in feat_cols if not c.startswith(USER_HIST_PREFIXES)]
    print(f"\nTotal v4 features: {len(feat_cols)} (pure-i2i: {len(pure_feat_cols)}) | Train: {train_df.height:,} | Val: {val_df.height:,}", flush=True)

    cat_maps = {}
    for c in CAT_FEATURES:
        uniq = catalog[c].drop_nulls().unique().sort().to_list()
        cat_maps[c] = {v: i for i, v in enumerate(uniq)}

    X_tr, y_tr, g_tr, w_tr, _, _ = df_to_numpy_sorted(train_df, feat_cols, cat_maps, req_weights_map)
    del train_df
    gc.collect()

    X_va, y_va, g_va, _, va_rids, va_items = df_to_numpy_sorted(val_df, feat_cols, cat_maps)
    # Row-level weights for binary objective
    w_tr_row = np.repeat(w_tr, g_tr).astype(np.float32)
    del val_df
    gc.collect()

    preds = {}
    best_iters = {}

    # ------------------------------------------------------------------
    # RTX 5070 GPU MODELS (XGBoost 3.4.1 CUDA — fast, user-weighted!)
    # ------------------------------------------------------------------
    print("\n=== BUILDING XGBOOST GPU QUANTILE DMATRIX (RTX 5070) ===", flush=True)
    dtrain_xgb = xgb.QuantileDMatrix(X_tr, label=y_tr.astype(np.float32), group=g_tr, weight=w_tr, max_bin=256)
    dval_xgb = xgb.QuantileDMatrix(X_va, label=y_va.astype(np.float32), group=g_va, ref=dtrain_xgb, max_bin=256)

    print("\n=== M1 (GPU): XGBoost rank:ndcg (user-weighted) ===", flush=True)
    t1 = time.time()
    m1 = xgb.train(
        {
            "objective": "rank:ndcg", "eval_metric": "ndcg@10",
            "tree_method": "hist", "device": "cuda",
            "learning_rate": 0.03, "max_depth": 7, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 42,
        },
        dtrain_xgb, num_boost_round=1500, evals=[(dval_xgb, "val")], early_stopping_rounds=80, verbose_eval=100,
    )
    m1.save_model("work/models_v4/xgb_ndcg.json")
    best_iters["xgb_ndcg"] = int(m1.best_iteration)
    preds["xgb_ndcg"] = m1.predict(dval_xgb, iteration_range=(0, m1.best_iteration + 1)).astype(np.float32)
    print(f"  Done in {time.time()-t1:.1f}s (best_iter={m1.best_iteration})", flush=True)
    eval_scores(va_rids, va_items, preds["xgb_ndcg"], val_tgts, "M1 (GPU): XGB rank:ndcg")

    print("\n=== M2 (GPU): XGBoost rank:pairwise (user-weighted) ===", flush=True)
    t2 = time.time()
    m2 = xgb.train(
        {
            "objective": "rank:pairwise", "eval_metric": "ndcg@10",
            "tree_method": "hist", "device": "cuda",
            "learning_rate": 0.04, "max_depth": 6, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 102,
        },
        dtrain_xgb, num_boost_round=1500, evals=[(dval_xgb, "val")], early_stopping_rounds=80, verbose_eval=100,
    )
    m2.save_model("work/models_v4/xgb_pair.json")
    best_iters["xgb_pair"] = int(m2.best_iteration)
    preds["xgb_pair"] = m2.predict(dval_xgb, iteration_range=(0, m2.best_iteration + 1)).astype(np.float32)
    print(f"  Done in {time.time()-t2:.1f}s (best_iter={m2.best_iteration})", flush=True)
    eval_scores(va_rids, va_items, preds["xgb_pair"], val_tgts, "M2 (GPU): XGB rank:pairwise")

    del dtrain_xgb, dval_xgb
    gc.collect()

    print("\n=== M3 (GPU): XGBoost binary:logistic (user-weighted) ===", flush=True)
    t3 = time.time()
    dtrain_bin = xgb.QuantileDMatrix(X_tr, label=y_tr.astype(np.float32), weight=w_tr_row, max_bin=256)
    dval_bin = xgb.QuantileDMatrix(X_va, label=y_va.astype(np.float32), ref=dtrain_bin, max_bin=256)
    m3 = xgb.train(
        {
            "objective": "binary:logistic", "eval_metric": "logloss",
            "tree_method": "hist", "device": "cuda",
            "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 202,
        },
        dtrain_bin, num_boost_round=1500, evals=[(dval_bin, "val")], early_stopping_rounds=80, verbose_eval=100,
    )
    m3.save_model("work/models_v4/xgb_bin.json")
    best_iters["xgb_bin"] = int(m3.best_iteration)
    p3 = m3.predict(dval_bin, iteration_range=(0, m3.best_iteration + 1))
    preds["xgb_bin"] = np.log(np.clip(p3, 1e-6, 1 - 1e-6) / (1 - np.clip(p3, 1e-6, 1 - 1e-6))).astype(np.float32)
    print(f"  Done in {time.time()-t3:.1f}s (best_iter={m3.best_iteration})", flush=True)
    eval_scores(va_rids, va_items, preds["xgb_bin"], val_tgts, "M3 (GPU): XGB binary")
    del dtrain_bin, dval_bin
    gc.collect()

    # M_PURE (GPU): Dedicated Pure-i2i Ranker for the 32.9% zero-prior-history test segment!
    print("\n=== M_PURE (GPU): Dedicated Pure-i2i XGB rank:ndcg ===", flush=True)
    tp = time.time()
    pure_idx = [feat_cols.index(c) for c in pure_feat_cols]
    dtr_p = xgb.QuantileDMatrix(X_tr[:, pure_idx], label=y_tr.astype(np.float32), group=g_tr, weight=w_tr, max_bin=256)
    dva_p = xgb.QuantileDMatrix(X_va[:, pure_idx], label=y_va.astype(np.float32), group=g_va, ref=dtr_p, max_bin=256)
    m_pure = xgb.train(
        {
            "objective": "rank:ndcg", "eval_metric": "ndcg@10",
            "tree_method": "hist", "device": "cuda",
            "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 50,
            "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 2.0, "reg_lambda": 25.0, "seed": 42,
        },
        dtr_p, num_boost_round=1000, evals=[(dva_p, "val")], early_stopping_rounds=60, verbose_eval=100,
    )
    m_pure.save_model("work/models_v4/xgb_pure_i2i.json")
    best_iters["xgb_pure_i2i"] = int(m_pure.best_iteration)
    print(f"  Pure-i2i GPU done in {time.time()-tp:.1f}s (best_iter={m_pure.best_iteration})", flush=True)
    del dtr_p, dva_p
    gc.collect()

    # ------------------------------------------------------------------
    # CPU 4-THREAD LIGHTGBM MODELS (user-weighted!)
    # ------------------------------------------------------------------
    cat_idx = [feat_cols.index(c) for c in CAT_FEATURES]
    dtrain_lgb = lgb.Dataset(X_tr, label=y_tr, group=g_tr, weight=w_tr_row, feature_name=feat_cols, categorical_feature=cat_idx, free_raw_data=False)
    dval_lgb = lgb.Dataset(X_va, label=y_va, group=g_va, feature_name=feat_cols, categorical_feature=cat_idx, reference=dtrain_lgb, free_raw_data=False)

    print("\n=== M4 (CPU 4t): LightGBM LambdaRank (user-weighted) ===", flush=True)
    t4 = time.time()
    m4 = lgb.train(
        {
            "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
            "lambdarank_truncation_level": 15, "learning_rate": 0.03, "num_leaves": 63,
            "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
            "reg_alpha": 2.0, "reg_lambda": 25.0, "cat_smooth": 50.0, "max_cat_to_onehot": 4,
            "n_jobs": 4, "verbose": -1, "seed": 42,
        },
        dtrain_lgb, num_boost_round=1000, valid_sets=[dval_lgb],
        callbacks=[lgb.early_stopping(60), lgb.log_evaluation(100)],
    )
    m4.save_model("work/models_v4/lgb_rank.txt")
    best_iters["lgb_rank"] = int(m4.best_iteration)
    preds["lgb_rank"] = m4.predict(X_va, num_iteration=m4.best_iteration, num_threads=4).astype(np.float32)
    print(f"  Done in {time.time()-t4:.1f}s (best_iter={m4.best_iteration})", flush=True)
    eval_scores(va_rids, va_items, preds["lgb_rank"], val_tgts, "M4 (CPU): LGBM LambdaRank")

    print("\n=== M5 (CPU 4t): LightGBM XENDCG (user-weighted) ===", flush=True)
    t5 = time.time()
    m5 = lgb.train(
        {
            "objective": "rank_xendcg", "metric": "ndcg", "ndcg_eval_at": [10],
            "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 300,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
            "reg_alpha": 2.0, "reg_lambda": 25.0, "cat_smooth": 50.0, "max_cat_to_onehot": 4,
            "n_jobs": 4, "verbose": -1, "seed": 102,
        },
        dtrain_lgb, num_boost_round=1000, valid_sets=[dval_lgb],
        callbacks=[lgb.early_stopping(60), lgb.log_evaluation(100)],
    )
    m5.save_model("work/models_v4/lgb_xendcg.txt")
    best_iters["lgb_xendcg"] = int(m5.best_iteration)
    preds["lgb_xendcg"] = m5.predict(X_va, num_iteration=m5.best_iteration, num_threads=4).astype(np.float32)
    print(f"  Done in {time.time()-t5:.1f}s (best_iter={m5.best_iteration})", flush=True)
    eval_scores(va_rids, va_items, preds["lgb_xendcg"], val_tgts, "M5 (CPU): LGBM XENDCG")

    # Save metadata & val predictions
    with open("work/models_v4/meta.json", "w") as f:
        json.dump(
            {
                "feat_cols": feat_cols,
                "pure_feat_cols": pure_feat_cols,
                "cat_features": CAT_FEATURES,
                "cat_maps": {k: {str(kk): vv for kk, vv in v.items()} for k, v in cat_maps.items()},
                "best_iters": best_iters,
            },
            f,
        )

    val_preds = pl.DataFrame({"request_id": va_rids, "item_id": va_items, **preds})
    val_preds.write_parquet("work/models_v4/val_preds.parquet")

    m_cols = ["xgb_ndcg", "xgb_pair", "xgb_bin", "lgb_rank", "lgb_xendcg"]
    val_norm = val_preds.with_columns([
        ((pl.col(c) - pl.col(c).mean().over("request_id")) / (pl.col(c).std().over("request_id") + 1e-6)).alias(f"{c}_z")
        for c in m_cols
    ])
    Z = np.column_stack([val_norm[f"{c}_z"].to_numpy() for c in m_cols])

    # Optimize blend on NORMAL USERS (<=6 reqs, matching Stepik test distribution!)
    norm_set = set(normal_rids["request_id"].to_list())
    norm_mask = np.array([r in norm_set for r in va_rids], dtype=np.bool_)

    print("\n=== v4 BLEND EVALUATION (ALL VAL & NORMAL-USER VAL) ===", flush=True)
    weight_grid = [
        (0.25, 0.20, 0.10, 0.25, 0.20),
        (0.25, 0.20, 0.05, 0.25, 0.25),
        (0.25, 0.25, 0.00, 0.25, 0.25),
        (0.30, 0.20, 0.10, 0.20, 0.20),
        (0.20, 0.20, 0.10, 0.25, 0.25),
        (0.20, 0.15, 0.15, 0.25, 0.25),
    ]
    best_norm_ndcg, best_w = -1.0, None
    for w in weight_grid:
        b = Z @ np.array(w, dtype=np.float32)
        r_all = eval_scores(va_rids, va_items, b, val_tgts, f"ALL  {w}")
        r_nrm = eval_scores(va_rids[norm_mask], va_items[norm_mask], b[norm_mask], val_tgts_norm, f"NORM {w}")
        if r_nrm["ndcg@10"] > best_norm_ndcg:
            best_norm_ndcg = r_nrm["ndcg@10"]
            best_w = w

    with open("work/models_v4/blend.json", "w") as f:
        json.dump({"models": m_cols, "weights": list(best_w), "pure_zero_prior_w": 0.25, "val_norm_ndcg@10": best_norm_ndcg}, f, indent=2)

    print(f"\nBEST v4 BLEND (NORMAL USERS): {best_w} -> NORM NDCG@10={best_norm_ndcg:.5f} | Total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
