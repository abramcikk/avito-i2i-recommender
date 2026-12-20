"""Build shared historical indexes once, then materialize bounded candidate batches."""

import logging

import polars as pl

from .config import Config
from .events import G, before
from .features.base import ITEM, FeatureTables, features, item_features
from .features.behavior import behavior, demand
from .features.sequence import sequence
from .retrieval import als, user_cf
from .retrieval.fusion import RetrievalIndex
from .retrieval.graph import SOURCE, build, neighbors
from .retrieval.multi import PAIR, augment, candidates, evidence, seeds
from .retrieval.popularity import local_trends, personal_history, pool, popular

log = logging.getLogger(__name__)


class Snapshot:
    """All item and user aggregates refer to a single exclusive cutoff in microseconds."""

    def __init__(
        self,
        history: pl.LazyFrame,
        cutoff: int,
        queries: pl.DataFrame,
        config: Config,
        catalog: pl.DataFrame | None = None,
    ):
        self.cut = cutoff
        self.past = before(history, cutoff)
        self.active = catalog.select(ITEM) if catalog is not None else None
        options = config.retrieval
        self.options = options
        width = options.search_limit
        als_index = als.fit_index(self.past, cutoff, queries, **options.als.model_dump())
        log.info("ALS groups: %d", len(als_index))
        personal, self.blocked = personal_history(self.past, queries)
        self.personal = self.available(personal.join(queries.select("q", *G), on="q")).drop(G)
        self.additional_anchors = seeds(queries, self.personal, cutoff)
        sources = pl.concat([queries.select(SOURCE), self.additional_anchors.select(SOURCE)])
        self.graph = self.available(build(self.past, sources, cutoff, config.graph))
        neighbors_table = neighbors(self.graph, "support", config.graph, width)
        self.statistics = self.available(popular(self.past, cutoff, queries, config.popularity))
        regional = pool(self.statistics, "weighted", width + options.reserve)
        trends = self.available(local_trends(self.past, cutoff, config.popularity, width))
        # The original prefix and its features use narrower source lists.
        self.neighbors_table = neighbors_table.filter(pl.col("neighbor_rank") <= options.prefix)
        self.regional = regional.filter(pl.col("pos") <= options.prefix + options.reserve)
        self.trends = trends.filter(pl.col("trend_rank") <= options.prefix)
        cf = options.user_cf
        users = user_cf.build_index(
            self.past,
            cutoff,
            queries,
            ridge=cf.ridge,
            decay=cf.decay,
            message=cf.message,
            favorite=cf.favorite,
        )
        self.index = RetrievalIndex(
            options=options,
            blocked=self.blocked,
            active=self.active,
            als=als_index,
            users=users,
            neighbors=neighbors_table,
            regional=regional,
            trends=trends,
        )
        # Second neighborhood treats all positive actions equally.
        self.secondary_users = user_cf.build_index(
            self.past, cutoff, queries, ridge=cf.ridge, decay=cf.decay, message=1, favorite=1
        )
        self.detail = item_features(self.past, self.statistics.select(ITEM), cutoff)
        self.demand = demand(self.past, cutoff, self.active) if catalog is not None else None

    def available(self, rows: pl.DataFrame) -> pl.DataFrame:
        # Historical validation has no catalog snapshot. Never consult today's catalog.
        if self.active is None:
            return rows
        return rows.join(self.active, on=ITEM, how="semi")

    def materialize(self, batch: pl.DataFrame) -> pl.DataFrame:
        keys = batch.select(SOURCE).unique()
        neighbors_table = self.neighbors_table.join(keys, on=SOURCE, how="semi")
        personal = self.personal.join(batch.select("q"), on="q", how="semi")
        signals = evidence(
            self.additional_anchors.join(batch, on="q", how="semi"), self.neighbors_table
        )
        base = candidates(
            batch,
            personal,
            neighbors_table,
            self.regional,
            self.blocked,
            self.trends,
            signals,
            limit=self.options.prefix,
        )
        pool_rows, scores, votes = self.index.expand(batch, base, personal, signals)
        tables = FeatureTables(
            statistics=self.statistics,
            personal=personal,
            neighbors=neighbors_table,
            regional=self.regional,
            trends=self.trends,
            graph=self.graph.join(keys, on=SOURCE, how="semi"),
            item_cache=self.detail,
        )
        rows = features(self.past, self.cut, batch, pool_rows, tables)
        rows = als.enrich(augment(rows, signals), scores)
        return self._add_behavior(batch, rows, votes)

    def _add_behavior(
        self, batch: pl.DataFrame, rows: pl.DataFrame, votes: pl.DataFrame
    ) -> pl.DataFrame:
        """Check candidate identity before joining dense feature blocks by position."""
        pairs = rows.select(PAIR)
        actions = behavior(self.past, self.cut, batch, pairs, demand_cache=self.demand)
        rows = user_cf.add_cf(rows, votes)
        secondary = user_cf.query(
            self.secondary_users,
            batch,
            self.blocked,
            k=self.options.user_cf.alternate_neighbors,
            limit=self.options.search_limit,
        )
        secondary_features = user_cf.add_cf(pairs, secondary)
        sequence_features = sequence(self.past, self.cut, batch, pairs)
        if any(
            not pairs.equals(part.select(PAIR))
            for part in (actions, rows, secondary_features, sequence_features)
        ):
            raise ValueError("Feature alignment changed during join")
        # Preserve the training column order: behavior precedes both CF blocks.
        return (
            rows.drop(user_cf.FIELDS)
            .hstack(actions.drop(PAIR))
            .hstack(rows.select(user_cf.FIELDS))
            .hstack(secondary_features.select(pl.col(user_cf.FIELDS).name.prefix("alt_")))
            .hstack(sequence_features.drop(PAIR))
        )
