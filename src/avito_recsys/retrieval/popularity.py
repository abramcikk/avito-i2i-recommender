"""Regional popularity, recent local signals and buyer history."""

import polars as pl

from avito_recsys.events import DAY, KEY, MSG, A, G, I, T, U, event, t

from ..config import Popularity


def popular(
    past: pl.LazyFrame, cutoff_us: int, queries: pl.DataFrame, config: Popularity
) -> pl.DataFrame:
    recent = past.filter(t >= cutoff_us - config.popularity_days * DAY)
    return (
        recent.group_by(*G, I)
        .agg(
            (event == "view").sum().alias("views"),
            (event == "favorite").sum().alias("favs"),
            (event == MSG).sum().alias("msgs"),
        )
        .collect(engine="streaming")
        .join(queries.select(G).unique(), on=G, how="semi")
        .with_columns(
            weighted=pl.col("views")
            + config.favorite_weight * pl.col("favs")
            + config.message_weight * pl.col("msgs")
        )
    )


def pool(stats: pl.DataFrame, field: str, limit: int = 120) -> pl.DataFrame:
    # Oversample before removing anchor and past contacts.
    return (
        stats.sort([field, I], descending=[True, False])
        .group_by(G)
        .agg(pl.col(I).head(limit))
        .explode(I)
        .with_columns(pos=pl.col(I).cum_count().over(G))
    )


def personal_history(
    past: pl.LazyFrame, queries: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    hist = past.join(queries.lazy().select(U).unique(), on=U, how="semi").collect(
        engine="streaming"
    )
    blocked = hist.filter(event == MSG).select(U, I).unique()
    # Reserve positions 1..100 for recent personal items, favorites first.
    personal = (
        hist.filter(event != MSG)
        .join(queries.select("q", *KEY, A), on=KEY)
        .group_by("q", U, A, I)
        .agg(t.max(), (event == "favorite").any().alias("fav"))
        .sort(["fav", T, I], descending=[True, True, False])
        .with_columns(pos=pl.col(I).cum_count().over("q"))
        .filter(pl.col("pos") <= 100)
    )
    return personal, blocked


def local_trends(
    past: pl.LazyFrame, cutoff_us: int, config: Popularity, limit: int = 100
) -> pl.DataFrame:
    # A viewer contributes one vote per listing, with a bonus for intent.
    keys = [*G, "location_id"]
    return (
        past.filter(t >= cutoff_us - DAY)
        .group_by(*keys, I, U)
        .agg(
            (event == "view").any().cast(pl.UInt32).alias("view"),
            (event == "favorite").any().cast(pl.UInt32).alias("fav"),
            (event == MSG).any().cast(pl.UInt32).alias("contact"),
        )
        .group_by(*keys, I)
        .agg(
            (
                pl.col("view")
                + config.favorite_weight * pl.col("fav")
                + config.message_weight * pl.col("contact")
            )
            .sum()
            .alias("score")
        )
        .collect(engine="streaming")
        .sort(["score", I], descending=[True, False])
        .group_by(keys)
        .agg(pl.col(I).head(limit))
        .explode(I)
        .with_columns(trend_rank=pl.col(I).cum_count().over(keys))
    )
