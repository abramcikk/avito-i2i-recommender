"""Query-level metrics with the full target denominator."""

import numpy as np
import polars as pl

from avito_recsys.events import I
from avito_recsys.retrieval.multi import PAIR


def evaluate(
    predictions: pl.DataFrame, truth: pl.DataFrame, query_count: int
) -> dict[str, float | int]:
    # Only nonempty targets have a defined ideal DCG. Missing hits contribute zero.
    counts = truth.group_by("q").len()
    if counts.is_empty():
        raise ValueError("No positive queries")
    discount = 1 / np.log2(np.arange(2, 12))
    hits = (
        predictions.join(truth, on=["q", I], how="semi")
        .filter(pl.col("rank") <= 100)
        .group_by("q")
        .agg(
            pl.len().alias("hits"),
            pl.when(pl.col("rank") <= 10)
            .then(1 / (pl.col("rank") + 1).log(2))
            .otherwise(0)
            .sum()
            .alias("dcg"),
        )
    )
    scores = counts.join(hits, on="q", how="left").fill_null(0)
    size = scores["len"].to_numpy()
    dcg = scores["dcg"].to_numpy()
    ndcg = dcg / discount.cumsum()[np.minimum(size, 10) - 1]
    return {
        "positive_queries": len(size),
        "ndcg10": float(ndcg.mean()),
        "recall100": float((scores["hits"].to_numpy() / size).mean()),
        "hit10": float((dcg > 0).mean()),
        "ndcg10_all": float(ndcg.sum() / query_count),
    }


def ranked(rows: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model scores")
    return (
        rows.select("q", I)
        .with_columns(score=pl.Series(scores))
        .sort(["q", "score", I], descending=[False, True, False])
        .with_columns(rank=pl.col(I).cum_count().over("q"))
        .drop("score")
    )


def recall(predictions: pl.DataFrame, truth: pl.DataFrame, k: int) -> float:
    hits = (
        predictions.filter(pl.col("rank") <= k)
        .join(truth, on=PAIR, how="semi")
        .group_by("q")
        .len(name="hits")
    )
    sizes = truth.group_by("q").len().join(hits, on="q", how="left").fill_null(0)
    return float((sizes["hits"] / sizes["len"]).mean())
