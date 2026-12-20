"""Preserve a 200-item prefix and expand it with collaborative candidates."""

from dataclasses import dataclass

import polars as pl

from avito_recsys.events import G, I
from avito_recsys.features.base import ITEM
from avito_recsys.retrieval.multi import PAIR

from ..config import Retrieval
from .als import batch_scores, top_list
from .multi import candidates
from .user_cf import UserIndex, query

LIMIT = 500

c = pl.col


def extend(base: pl.DataFrame, extra: pl.DataFrame, limit: int = LIMIT) -> pl.DataFrame:
    """Append unseen items in source order without displacing existing candidates."""
    fresh = extra.join(base, on=PAIR, how="anti").sort(["q", "rank", I])
    return (
        pl.concat([base, fresh])
        .with_columns(rank=c(I).cum_count().over("q"))
        .filter(c("rank") <= limit)
    )


def expand_cf(
    base: pl.DataFrame,
    mixed: pl.DataFrame,
    cf: pl.DataFrame,
    limit: int = LIMIT,
    *,
    search_limit: int = LIMIT,
) -> pl.DataFrame:
    links = cf.select(*PAIR, c("cf_rank").cast(pl.UInt32).alias("rank"))
    return extend(base, merge(mixed, links, 3, "rank", limit=search_limit), limit)


def original_positions(scores: pl.DataFrame, limit: int = 220) -> pl.DataFrame:
    return scores.with_columns(
        als_position=pl.when(c("als_position") > limit).then(0).otherwise(c("als_position"))
    )


def merge(
    base: pl.DataFrame,
    links: pl.DataFrame,
    stride: int,
    rank_col: str = "vm_rank",
    *,
    limit: int = 200,
) -> pl.DataFrame:
    # Keep the first ten slots, then interleave one additional candidate every stride slots.
    r = c("rank")
    promoted = links.filter(c(rank_col) <= limit).select(
        *PAIR, (10 + stride * c(rank_col)).alias("priority")
    )
    existing = base.select(
        *PAIR,
        (r + (r.cast(pl.Int32) - 10).clip(0, None).cast(pl.UInt32) // (stride - 1)).alias(
            "priority"
        ),
    )
    return (
        pl.concat([existing, promoted])
        .group_by(PAIR)
        .agg(c("priority").min())
        .sort(["q", "priority", I])
        .with_columns(rank=c(I).cum_count().over("q"))
        .filter(c("rank") <= limit)
        .select(*PAIR, "rank")
    )


@dataclass(frozen=True, kw_only=True)
class RetrievalIndex:
    """Read-only sources shared by all batches at one cutoff."""

    options: Retrieval
    blocked: pl.DataFrame
    active: pl.DataFrame | None
    als: dict
    users: UserIndex
    neighbors: pl.DataFrame
    regional: pl.DataFrame
    trends: pl.DataFrame

    def expand(
        self, batch: pl.DataFrame, base: pl.DataFrame, personal: pl.DataFrame, signals: pl.DataFrame
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Return candidates, prefix-compatible ALS features and buyer votes."""
        options = self.options
        width = options.search_limit
        votes = query(self.users, batch, self.blocked, k=options.user_cf.neighbors, limit=width)
        extra = candidates(
            batch,
            personal,
            self.neighbors,
            self.regional,
            self.blocked,
            self.trends,
            signals,
            limit=width,
        )
        known = pl.concat([frame.select(PAIR) for frame in (base, extra, votes)]).unique()
        groups = batch.select("q", *G)

        def available(rows: pl.DataFrame) -> pl.DataFrame:
            if self.active is None:
                return rows
            return rows.join(groups, on="q").join(self.active, on=ITEM, how="semi").drop(G)

        scores = available(
            batch_scores(self.als, batch, known, self.blocked, limit=width + options.reserve)
        )
        # Prefix features must retain the positional scale used during training.
        prefix_scores = original_positions(scores, options.prefix + options.reserve)
        prefix = merge(base, top_list(prefix_scores), 3, "rank", limit=options.prefix)
        mixed = merge(extra, top_list(scores), 3, "rank", limit=width)
        expanded = expand_cf(
            prefix, mixed, available(votes), limit=options.candidates, search_limit=width
        )
        return expanded, prefix_scores, votes
