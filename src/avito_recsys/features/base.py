"""Point-in-time statistics for candidates and buyers."""

from dataclasses import dataclass

import polars as pl

from avito_recsys.events import DAY, KEY, MSG, A, G, I, T, U, event, t
from avito_recsys.retrieval.graph import SOURCE

LOC = "location_id"

ITEM = [*G, I]

HOUR = DAY // 24

c = pl.col


def item_features(past: pl.LazyFrame, items: pl.DataFrame, cutoff_us: int) -> pl.DataFrame:
    recent = past.filter(t >= cutoff_us - 7 * DAY).join(items.lazy(), on=ITEM, how="semi")
    view = event == "view"
    return (
        recent.group_by(ITEM)
        .agg(
            c(U).n_unique().alias("audience7"),
            c(LOC).sort_by([T, LOC]).last().alias("last_location"),
            ((cutoff_us - t.max()) / HOUR).alias("idle_hours"),
            ((cutoff_us - t.min()) / HOUR).alias("observed_hours"),
            *[
                (condition & (t >= cutoff_us - hours * HOUR)).sum().alias(f"{name}_{hours}h")
                for hours in [1, 6, 24]
                for name, condition in [
                    ("views", view),
                    ("favorites", event == "favorite"),
                    ("messages", event == MSG),
                ]
            ],
        )
        .collect(engine="streaming")
    )


@dataclass(frozen=True, kw_only=True)
class FeatureTables:
    """Statistics and source ranks for a single query batch."""

    statistics: pl.DataFrame
    personal: pl.DataFrame
    neighbors: pl.DataFrame
    regional: pl.DataFrame
    trends: pl.DataFrame
    graph: pl.DataFrame
    item_cache: pl.DataFrame | None = None


def features(
    past: pl.LazyFrame,
    cutoff_us: int,
    queries: pl.DataFrame,
    candidates: pl.DataFrame,
    tables: FeatureTables,
) -> pl.DataFrame:
    """Build one row per candidate. Missing ages and source positions use -1."""
    base = candidates.join(queries, on="q").rename({"rank": "retrieval_rank"})
    items = base.select(ITEM).unique()
    detail = (
        item_features(past, items, cutoff_us)
        if tables.item_cache is None
        else tables.item_cache.join(items, on=ITEM, how="semi")
    )
    history = past.join(queries.lazy().select(U).unique(), on=U, how="semi").collect(
        engine="streaming"
    )
    users = history.group_by(U).agg(
        pl.len().alias("user_events"),
        c(I).n_unique().alias("user_items"),
        (event == MSG).sum().alias("user_contacts"),
        (event == "favorite").sum().alias("user_favorites"),
    )
    group = history.group_by(KEY).agg(
        c(I).n_unique().alias("group_items"),
        (event == MSG).sum().alias("group_contacts"),
        (t >= cutoff_us - DAY).sum().alias("group_events24"),
    )
    local = history.group_by(*KEY, LOC).agg(pl.len().alias("local_events"))
    interaction = history.group_by(*KEY, I).agg(
        (event == "view").sum().alias("my_views"),
        (event == "favorite").sum().alias("my_favs"),
        (t >= cutoff_us - DAY).sum().alias("my_events24"),
        ((cutoff_us - t.max()) / HOUR).alias("my_idle_hours"),
        ((t.max() - t.min()) / HOUR).alias("my_span"),
        ((cutoff_us - t.filter(event == "favorite").max()) / HOUR).alias("fav_age"),
    )
    anchor = tables.statistics.select(
        *G, c(I).alias(A), c("views").alias("anchor_views"), c("msgs").alias("anchor_msgs")
    )
    frame = base
    for table, keys in [
        (users, [U]),
        (group, KEY),
        (local, [*KEY, LOC]),
        (interaction, [*KEY, I]),
        (anchor, SOURCE),
        (tables.statistics, ITEM),
        (detail, ITEM),
        (tables.personal.select("q", I, c("pos").alias("personal_rank")), ["q", I]),
        (tables.regional.rename({"pos": "regional_rank"}), ITEM),
        (tables.trends, [*ITEM, LOC]),
        (tables.neighbors, [*SOURCE, I]),
        (tables.graph, [*SOURCE, I]),
    ]:
        frame = frame.join(table, on=keys, how="left", validate="m:1")
    positions = ["personal_rank", "regional_rank", "neighbor_rank", "trend_rank"]
    frame = (
        frame.with_columns(
            ((cutoff_us - c(T)) / HOUR).alias("anchor_age"),
            (c(LOC) == c("last_location")).fill_null(False).alias("same_location"),
            pl.sum_horizontal([c(k).is_not_null().cast(pl.Int8) for k in positions]).alias(
                "sources"
            ),
            *[
                c(k).cast(pl.Float32).fill_null(-1)
                for k in positions + ["idle_hours", "my_idle_hours", "fav_age"]
            ],
        )
        .drop(*KEY, LOC, T, A, "last_location")
        .fill_null(0)
    )
    return (
        frame.with_columns(
            ((c("msgs") + 1) / (c("views") + 50)).alias("message_rate"),
            ((c("favs") + 1) / (c("views") + 20)).alias("save_rate"),
            (c("views_6h") / (c("views_24h") + 1)).alias("recent_share"),
            (c("support") / (c("audience") + 10).sqrt()).alias("similarity"),
            (c("my_idle_hours") - c("anchor_age")).alias("hours_before_anchor"),
        )
        .with_columns(pl.exclude("q", I).cast(pl.Float32))
        .sort(["q", I])
    )
