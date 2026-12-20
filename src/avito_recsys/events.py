"""Event schema, exclusive time boundary and request eligibility."""

import polars as pl

DAY = 86_400_000_000

U, I, E, T = "user_id", "item_id", "event_type", "event_time_offset_us"

G = ["microcat_id", "region_id"]

KEY = [U, *G]

A = "anchor_item_id"

MSG = "first_text_message"

t = pl.col(T)

event = pl.col(E)


def before(history: pl.LazyFrame, cutoff_us: int) -> pl.LazyFrame:
    return history.filter(t < cutoff_us)


def anchors(past: pl.LazyFrame, cutoff_us: int) -> pl.DataFrame:
    # No historical catalog snapshot: use metadata observed at view time.
    return (
        past.filter((t >= cutoff_us - DAY // 4) & (event == "view"))
        .select(*KEY, I, T, "location_id")
        .collect()
        .sort([T, I, "location_id"], descending=[True, False, False])
        .unique(KEY, keep="first", maintain_order=True)
        .rename({I: A})
        .sort(KEY)
        .with_row_index("q")
    )


def eligible(pairs: pl.DataFrame, blocked: pl.DataFrame) -> pl.DataFrame:
    return pairs.filter(pl.col(I) != pl.col(A)).join(blocked, on=[U, I], how="anti")


def targets(
    history: pl.LazyFrame, cutoff_us: int, queries: pl.DataFrame, blocked: pl.DataFrame
) -> pl.DataFrame:
    messages = (
        history.filter((t >= cutoff_us) & (t < cutoff_us + DAY) & (event == MSG))
        .select(*KEY, I)
        .collect()
    )
    return eligible(messages.join(queries, on=KEY), blocked).select("q", I).unique()
