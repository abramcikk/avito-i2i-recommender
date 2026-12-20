"""Session co-occurrence and view-to-message edges."""

import logging

import polars as pl

from avito_recsys.events import DAY, KEY, MSG, A, G, I, T, U, before, event, t

from ..config import Graph

SOURCE = [*G, A]

logger = logging.getLogger(__name__)


def sessions(history: pl.LazyFrame, cutoff_us: int, config: Graph) -> pl.DataFrame:
    """Split at inactivity gaps, then cap consecutive events to bound pair cost."""
    recent = (
        before(history, cutoff_us)
        .filter((t >= cutoff_us - config.days * DAY) & event.is_in(["view", MSG]))
        .select(*KEY, I, T, (event == MSG).alias("msg"))
        .collect()
        .unique()
        .sort([*KEY, T, I, "msg"])
    )
    new_group = pl.any_horizontal(pl.col(k) != pl.col(k).shift() for k in KEY)
    gap = t.diff() > config.gap_minutes * 60_000_000
    # Forward-fill the row index of each session start, avoiding a large window join.
    row = pl.int_range(pl.len(), dtype=pl.UInt32)
    start = pl.when((new_group | gap).fill_null(True)).then(row).forward_fill()
    return (
        recent.with_columns(start=start)
        .with_columns(sid=row - (row - pl.col("start")) % config.session_cap)
        .group_by("sid", I)
        .agg(
            *[pl.col(k).first() for k in KEY],
            t.filter(~pl.col("msg")).min().alias("first_view"),
            t.filter(~pl.col("msg")).max().alias("last_view"),
            t.filter(pl.col("msg")).max().alias("contact"),
        )
    )


def edges(left: pl.DataFrame, right: pl.DataFrame, cutoff_us: int, config: Graph) -> pl.DataFrame:
    # A user contributes at most one vote per edge, even after repeated sessions.
    pairs = (
        left.join(right, on="sid")
        .filter(pl.col(A) != pl.col(I))
        .with_columns(sent=(pl.col("contact") > pl.col("first_view")).fill_null(False))
        .filter(pl.col("last_view").is_not_null() | pl.col("sent"))
    )
    age = (cutoff_us - pl.max_horizontal("first_view", "last_view")) / DAY
    weight = (1000 * pl.lit(2.0).pow(-age / config.half_life_days)).round().cast(pl.UInt32)
    return (
        pairs.with_columns(w=weight)
        .group_by("source", I, U)
        .agg(
            pl.col("w").filter(pl.col("last_view").is_not_null()).max().fill_null(0).alias("vv"),
            pl.col("w").filter(pl.col("sent")).max().fill_null(0).alias("vm"),
        )
        .group_by("source", I)
        .agg((pl.col("vv") > 0).sum().alias("support"), pl.col("vv").sum(), pl.col("vm").sum())
    )


def build(
    history: pl.LazyFrame, queries: pl.DataFrame, cutoff_us: int, config: Graph
) -> pl.DataFrame:
    s = sessions(history, cutoff_us, config)
    source = queries.select(SOURCE).unique().sort(SOURCE).with_row_index("source")
    viewed = s.filter(pl.col("first_view").is_not_null())
    audiences = viewed.group_by(*G, I).agg(pl.col(U).n_unique().alias("audience"))
    left = viewed.rename({I: A}).join(source, on=SOURCE).select("source", "sid", U, A, "first_view")
    right = s.select("sid", I, "last_view", "contact")
    logger.info("%d session items, %d anchor occurrences", len(s), len(left))
    del s, viewed
    result = []
    partitions = left.with_columns(bucket=pl.col("source") % config.partitions).partition_by(
        "bucket"
    )
    # Run the same aggregation on an empty frame to preserve ID and count dtypes.
    for part in partitions or [left]:
        subset = right.join(part.select("sid"), on="sid", how="semi")
        counts = edges(part, subset, cutoff_us, config)
        result.append(
            counts.join(source, on="source")
            .drop("source")
            .join(audiences, on=[*G, I], how="left")
            .fill_null(0)
        )
    return pl.concat(result)


def neighbors(graph: pl.DataFrame, mode: str, config: Graph, k: int = 100) -> pl.DataFrame:
    # Anchor-side cosine denominator is constant within each ranked list.
    denom = (pl.col("audience") + config.smoothing).sqrt()
    score = {
        "support": pl.col("support"),
        "decay": pl.col("vv") / denom,
        "messages": (pl.col("vv") + config.message_boost * pl.col("vm")) / denom,
    }[mode]
    return (
        graph.with_columns(score=score)
        .filter(pl.col("score") > 0)
        .sort(["score", I], descending=[True, False])
        .group_by(SOURCE)
        .agg(pl.col(I).head(k))
        .explode(I)
        .with_columns(neighbor_rank=pl.col(I).cum_count().over(SOURCE))
    )
