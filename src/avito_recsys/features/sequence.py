"""Historical sequence signals, evaluated before the cutoff."""

import polars as pl

from avito_recsys.events import DAY, KEY, MSG, A, G, I, T, U, before, event, t
from avito_recsys.features.base import HOUR, ITEM, LOC
from avito_recsys.retrieval.multi import PAIR

c = pl.col

GAP = HOUR // 2

view = event == "view"

contact = event == MSG

save = event == "favorite"


def sequence(
    history: pl.LazyFrame, cutoff_us: int, queries: pl.DataFrame, pairs: pl.DataFrame
) -> pl.DataFrame:
    past = before(history, cutoff_us)
    buyers = (
        past.join(queries.lazy().select(U).unique(), on=U, how="semi")
        .collect(engine="streaming")
        .unique()
        .sort([U, T, I, "event_type", LOC])
    )
    # Global sessions: browsing a different category also keeps the session alive.
    buyers = buyers.with_columns(
        session=(t.diff().over(U) > GAP).fill_null(True).cast(pl.UInt32)
    ).with_columns(session=c("session").cum_sum().over(U))
    events = (
        buyers.join(queries.select(*KEY, "q", A), on=KEY)
        .sort(["q", T, I, "event_type", LOC])
        .with_columns(
            current=c("session") == c("session").max().over("q"),
            previous=c(I).shift().over(["q", "session"]),
            following=c(I).shift(-1).over(["q", "session"]),
            prev_time=t.shift().over(["q", "session"]),
            next_time=t.shift(-1).over(["q", "session"]),
            order=t.rank("dense", descending=True).over("q"),
            last_contact=t.filter(contact).max().over("q"),
            prev_visit=t.diff().over(PAIR) / 1e6,
        )
    )
    current = c("current")
    recent = c("order") <= 5
    after = (t > c("last_contact")).fill_null(False)
    prev_anchor = (c("previous") == c(A)) & (c("prev_time") < t)
    next_anchor = (c("following") == c(A)) & (c("next_time") > t)
    actions = events.group_by(PAIR).agg(
        c("session").n_unique().alias("visits"),
        (view & current).sum().alias("session_views"),
        (save & current).any().alias("session_save"),
        (view & recent).sum().alias("views5"),
        (view & after).sum().alias("after_contact"),
        (save & after).any().alias("saved_after_contact"),
        (c("previous") != c(I)).sum().alias("switches_in"),
        prev_anchor.sum().alias("from_anchor"),
        next_anchor.sum().alias("to_anchor"),
        ((c("next_time") - t).filter(next_anchor).min() / 1e6).alias("to_anchor_seconds"),
        c("prev_visit").filter(c("prev_visit") > 0).last().alias("return_seconds"),
        ((t.filter(save).min() - t.filter(view).min()) / 1e6).alias("save_delay"),
        ((c("next_time") - t).filter(view).sum() / 1e6).alias("visible_seconds"),
        save.last().alias("ends_saved"),
    )
    context = events.group_by("q").agg(
        c(I).filter(current).n_unique().alias("session_items"),
        (contact & current).sum().alias("session_contacts"),
        (save & current).sum().alias("session_saves"),
        ((t.max() - t.filter(current).min()) / 1e6).alias("session_span"),
        c(LOC).filter(contact).last().alias("last_msg_loc"),
        c(LOC).filter(save).last().alias("last_save_loc"),
        c(LOC).filter(current).n_unique().alias("session_locations"),
    )
    loc = events.group_by("q", LOC).agg(
        recent.sum().alias("location5"),
        c("order").min().alias("location_order"),
        c(I).filter(current).n_unique().alias("location_items"),
        (contact & current).sum().alias("location_contacts"),
        (save & current).sum().alias("location_saves"),
        (view & after).sum().alias("location_after_contact"),
    )
    # Use only the most recent observed location in the historical window.
    frame = pairs.select(PAIR).join(queries.select("q", *G), on="q", maintain_order="left")
    observed = (
        past.filter(t >= cutoff_us - 7 * DAY)
        .join(frame.select(ITEM).unique().lazy(), on=ITEM, how="semi")
        .group_by(ITEM)
        .agg(c(LOC).sort_by([T, LOC]).last())
        .collect(engine="streaming")
    )
    for table, keys in [(observed, ITEM), (loc, ["q", LOC]), (context, ["q"]), (actions, PAIR)]:
        frame = frame.join(table, on=keys, how="left", validate="m:1", maintain_order="left")
    return (
        frame.with_columns(
            last_message_match=c(LOC) == c("last_msg_loc"),
            last_save_match=c(LOC) == c("last_save_loc"),
            location_share=c("location_items") / c("session_items"),
        )
        .drop(*G, LOC, "last_msg_loc", "last_save_loc")
        .select(*PAIR, pl.exclude(*PAIR).cast(pl.Float32).fill_null(-1).name.prefix("seq_"))
    )
