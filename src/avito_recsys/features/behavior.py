"""Historical behavior signals, evaluated before the cutoff."""

import polars as pl

from avito_recsys.events import DAY, KEY, MSG, A, G, I, T, U, before, event, t
from avito_recsys.features.base import HOUR, ITEM, LOC
from avito_recsys.retrieval.multi import PAIR

c = pl.col

MINUTE = HOUR // 60

view = event == "view"

contact = event == MSG

save = event == "favorite"


def demand(past: pl.LazyFrame, cutoff_us: int, items: pl.DataFrame) -> pl.DataFrame:
    """Activity of other buyers and aggregate contact recency by listing."""
    return (
        past.filter(t >= cutoff_us - 7 * DAY)
        .join(items.lazy(), on=ITEM, how="semi")
        .group_by(ITEM)
        .agg(
            c(LOC).sort_by([T, LOC]).last().alias("candidate_loc"),
            ((cutoff_us - t.filter(contact).max()) / HOUR).alias("since_contact"),
            ((cutoff_us - t.filter(save).max()) / HOUR).alias("since_save"),
            ((cutoff_us - t.filter(view).max()) / HOUR).alias("since_view"),
            (view & (t >= cutoff_us - 15 * MINUTE)).sum().alias("views15m"),
            c(U).filter(view & (t >= cutoff_us - DAY)).n_unique().alias("viewers24"),
            c(U).filter(view).n_unique().alias("viewers7d"),
            c(U).filter(contact).n_unique().alias("writers7d"),
            ((cutoff_us - t) // DAY).filter(contact).n_unique().alias("contact_days"),
            ((cutoff_us - t) // DAY).filter(view).n_unique().alias("view_days"),
        )
        .collect(engine="streaming")
    )


def behavior(
    event_log: pl.LazyFrame,
    cutoff_us: int,
    queries: pl.DataFrame,
    pairs: pl.DataFrame,
    *,
    demand_cache: pl.DataFrame | None = None,
) -> pl.DataFrame:
    past = before(event_log, cutoff_us)
    buyers = (
        past.join(queries.lazy().select(U).unique(), on=U, how="semi")
        .collect(engine="streaming")
        .unique()
        .sort([U, T, I, "event_type"])
    )
    # The next distinct timestamp is a proxy for attention, censored at 30 min.
    times = (
        buyers.select(U, T)
        .unique()
        .sort([U, T])
        .with_columns(pause=((t.shift(-1).over(U) - t) / 1e6).clip(0, 1800))
    )
    hist = buyers.join(times, on=[U, T]).join(queries.select(*KEY, "q", A), on=KEY)
    actions = (
        hist.group_by(PAIR)
        .agg(
            t.max().alias("last_time"),
            ((cutoff_us - t) // DAY).n_unique().alias("my_days"),
            ((cutoff_us - t) // HOUR).n_unique().alias("my_hours"),
            c("pause").filter(view).max().alias("max_pause"),
            c("pause").filter(view).sort_by(t.filter(view)).last().alias("last_pause"),
            (view & (t >= cutoff_us - HOUR)).sum().alias("my_views1h"),
            (view & (t > t.filter(save).min())).sum().alias("views_after_save"),
        )
        .with_columns(last_order=c("last_time").rank("dense", descending=True).over("q"))
    )
    context = hist.group_by("q").agg(
        (contact & (t >= cutoff_us - DAY)).sum().alias("recent_contacts"),
        ((cutoff_us - t.filter(contact).max()) / HOUR).alias("my_contact_age"),
        c(I).filter(t >= cutoff_us - HOUR).n_unique().alias("items1h"),
        (c(I) == c(A)).sum().alias("anchor_events"),
        (save & (c(I) == c(A))).any().alias("anchor_saved"),
        (contact & (c(I) == c(A))).any().alias("anchor_contacted"),
        t.max().alias("last_group_event"),
    )
    loc = (
        hist.group_by("q", LOC)
        .agg(
            c(I).n_unique().alias("loc_items"),
            (t >= cutoff_us - DAY).sum().alias("loc_recent"),
            contact.sum().alias("loc_contacts"),
            save.sum().alias("loc_saves"),
            ((cutoff_us - t.max()) / HOUR).alias("loc_age"),
        )
        .rename({LOC: "candidate_loc"})
    )
    frame = pairs.select(PAIR).join(queries.select("q", *G), on="q", maintain_order="left")
    detail = (
        demand(past, cutoff_us, frame.select(ITEM).unique())
        if demand_cache is None
        else demand_cache
    )
    for table, keys in [
        (detail, ITEM),
        (loc, ["q", "candidate_loc"]),
        (context, ["q"]),
        (actions, PAIR),
    ]:
        frame = frame.join(table, on=keys, how="left", validate="m:1", maintain_order="left")
    return (
        frame.with_columns(
            ((c("last_group_event") - c("last_time")) / MINUTE).alias("minutes_behind"),
            ((1 + c("writers7d")) / (20 + c("viewers7d"))).alias("writer_ratio"),
            (c("viewers24") / (1 + c("viewers7d"))).alias("daily_share"),
        )
        .drop(*G, "last_time", "last_group_event", "candidate_loc")
        .with_columns(pl.exclude(*PAIR).cast(pl.Float32).fill_null(-1))
    )
