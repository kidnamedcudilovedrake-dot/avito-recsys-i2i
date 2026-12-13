import numpy as np
import polars as pl


def evaluate_predictions(
    preds_df: pl.DataFrame,
    targets_df: pl.DataFrame,
    k_ndcg: int = 10,
    k_recall: int = 100,
) -> dict:
    """
    Compute exact NDCG@k_ndcg and Recall@k_recall (plus Recall@10, Recall@50).

    preds_df: columns ['request_id', 'item_id', 'rank'] where rank is 1-based (1..K)
    targets_df: columns ['request_id', 'target_item_id'] (all eligible ground-truth items R_q)
    """
    # Count |R_q| per request
    req_gt_cnt = targets_df.group_by("request_id").len().rename({"len": "n_rel"})
    n_requests = req_gt_cnt.height

    # Precompute DCG discounts for ranks 1..k_ndcg
    discounts = 1.0 / np.log2(np.arange(1, max(k_ndcg, 10) + 1) + 1.0)
    idcg_cum = np.cumsum(discounts)

    # Mark hits
    hits = preds_df.join(
        targets_df.with_columns(pl.lit(1).alias("rel")),
        left_on=["request_id", "item_id"],
        right_on=["request_id", "target_item_id"],
        how="inner",
    )

    # Compute DCG@k_ndcg per request
    hits_ndcg = hits.filter(pl.col("rank") <= k_ndcg).with_columns(
        (1.0 / (pl.col("rank").cast(pl.Float64) + 1.0).log(2.0)).alias("dcg_term")
    )
    dcg_per_req = hits_ndcg.group_by("request_id").agg(pl.col("dcg_term").sum().alias("dcg"))

    # Recall hits at 10, 50, k_recall
    rec_10 = hits.filter(pl.col("rank") <= 10).group_by("request_id").len().rename({"len": "hits_10"})
    rec_50 = hits.filter(pl.col("rank") <= 50).group_by("request_id").len().rename({"len": "hits_50"})
    rec_k = hits.filter(pl.col("rank") <= k_recall).group_by("request_id").len().rename({"len": "hits_k"})

    eval_df = (
        req_gt_cnt
        .join(dcg_per_req, on="request_id", how="left")
        .join(rec_10, on="request_id", how="left")
        .join(rec_50, on="request_id", how="left")
        .join(rec_k, on="request_id", how="left")
        .with_columns([
            pl.col("dcg").fill_null(0.0),
            pl.col("hits_10").fill_null(0),
            pl.col("hits_50").fill_null(0),
            pl.col("hits_k").fill_null(0),
        ])
    )

    n_rel_arr = eval_df["n_rel"].to_numpy()
    dcg_arr = eval_df["dcg"].to_numpy()
    idcg_arr = idcg_cum[np.minimum(n_rel_arr, k_ndcg) - 1]
    ndcg = float(np.mean(dcg_arr / idcg_arr))

    recall_10 = float(np.mean(eval_df["hits_10"].to_numpy() / n_rel_arr))
    recall_50 = float(np.mean(eval_df["hits_50"].to_numpy() / n_rel_arr))
    recall_k = float(np.mean(eval_df["hits_k"].to_numpy() / n_rel_arr))
    hitrate_10 = float(np.mean(eval_df["hits_10"].to_numpy() > 0))

    return {
        "n_requests": n_requests,
        f"ndcg@{k_ndcg}": ndcg,
        "hitrate@10": hitrate_10,
        "recall@10": recall_10,
        "recall@50": recall_50,
        f"recall@{k_recall}": recall_k,
    }
