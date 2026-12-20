"""Weighted voting across recent views and favorites."""

import polars as pl

from avito_recsys.events import DAY, A, G, I, T, U, eligible

from .graph import SOURCE

PAIR = ["q", I]

LIMIT = 200


def seeds(queries: pl.DataFrame, personal: pl.DataFrame, cutoff_us: int) -> pl.DataFrame:
    """Use up to four recent listings and two recent favorites per request."""
    other = (
        personal.filter((pl.col(I) != pl.col(A)) & (pl.col(T) >= cutoff_us - 7 * DAY))
        .join(queries.select("q", *G), on="q")
        .sort(["q", T, I], descending=[False, True, False])
        .with_columns(
            recency=pl.col(I).cum_count().over("q"),
            favorite_no=pl.col("fav").cast(pl.UInt32).cum_sum().over("q"),
        )
        .filter((pl.col("recency") <= 4) | (pl.col("fav") & (pl.col("favorite_no") <= 2)))
    )
    return other.select(
        "q", *G, pl.col(I).alias(A), "fav", ((cutoff_us - pl.col(T)) / (DAY // 24)).alias("age")
    )


def evidence(other: pl.DataFrame, neighbors: pl.DataFrame) -> pl.DataFrame:
    # Integer votes make fusion independent of parallel group aggregation order.
    weight = (1 + pl.col("fav").cast(pl.Int32)) / (1 + pl.col("age") / 24)
    votes = other.join(neighbors.filter(pl.col("neighbor_rank") <= 80), on=SOURCE).with_columns(
        vote=(1_000_000 * weight / (10 + pl.col("neighbor_rank"))).round().cast(pl.Int32)
    )
    return (
        votes.group_by(PAIR)
        .agg(
            pl.len().alias("seed_count"),
            pl.col("fav").sum().alias("favorite_seeds"),
            pl.col("vote").sum().alias("vote_sum"),
            pl.col("vote").max().alias("best_vote"),
            pl.col("neighbor_rank").min().alias("best_seed_rank"),
            pl.col("age").min().alias("seed_age"),
        )
        .sort(["vote_sum", I], descending=[True, False])
        .with_columns(multi_rank=pl.col(I).cum_count().over("q"))
    )


def candidates(
    queries: pl.DataFrame,
    personal: pl.DataFrame,
    neighbors: pl.DataFrame,
    regional: pl.DataFrame,
    blocked: pl.DataFrame,
    trends: pl.DataFrame,
    signals: pl.DataFrame | None = None,
    *,
    limit: int = LIMIT,
) -> pl.DataFrame:
    """Interleave local and graph items. Use regional popularity as backfill."""
    graph = queries.select("q", *SOURCE).join(neighbors, on=SOURCE).select(*PAIR, "neighbor_rank")
    if signals is not None:
        graph = (
            graph.join(signals.select(*PAIR, "vote_sum"), on=PAIR, how="full", coalesce=True)
            .with_columns(
                score=(2_000_000 / (10 + pl.col("neighbor_rank"))).fill_null(0)
                + pl.col("vote_sum").fill_null(0)
            )
            .sort(["score", I], descending=[True, False])
            .with_columns(neighbor_rank=pl.col(I).cum_count().over("q"))
        )
    local = queries.join(trends, on=[*G, "location_id"])
    fallback = queries.join(regional, on=G)
    merged = pl.concat(
        [
            personal.select(*PAIR, "pos"),
            graph.select(*PAIR, (99 + 2 * pl.col("neighbor_rank")).alias("pos")),
            local.select(*PAIR, (100 + 2 * pl.col("trend_rank")).alias("pos")),
            fallback.select(*PAIR, (100 + 2 * limit + pl.col("pos")).alias("pos")),
        ]
    )
    merged = merged.group_by(PAIR).agg(pl.col("pos").min()).join(queries.select("q", A, U), on="q")
    return (
        eligible(merged, blocked)
        .sort(["q", "pos", I])
        .with_columns(rank=pl.col(I).cum_count().over("q"))
        .filter(pl.col("rank") <= limit)
        .select(*PAIR, "rank")
    )


def augment(frame: pl.DataFrame, signals: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.join(signals, on=PAIR, how="left", validate="1:1")
        .fill_null(0)
        .with_columns(pl.exclude(*PAIR).cast(pl.Float32))
        .sort(PAIR)
    )
