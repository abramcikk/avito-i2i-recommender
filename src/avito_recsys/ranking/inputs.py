"""Aligned, right-padded histories and candidates."""

import numpy as np
import polars as pl

from avito_recsys.events import DAY, KEY, MSG, G, I, T, before, event, t
from avito_recsys.features.base import HOUR, ITEM
from avito_recsys.retrieval.multi import PAIR

from ..config import CANDIDATE_WIDTH as WIDTH
from ..config import EMBEDDING_DIM as DIM
from ..config import HISTORY_LENGTH as LENGTH


def history(event_log: pl.LazyFrame, cutoff_us: int, queries: pl.DataFrame) -> pl.DataFrame:
    # Right padding allows a causal mask to exclude both future and padded keys.
    return (
        before(event_log, cutoff_us)
        .filter(t >= cutoff_us - 7 * DAY)
        .join(queries.lazy().select(*KEY, "q"), on=KEY)
        .select("q", *ITEM, T, "event_type")
        .collect(engine="streaming")
        .unique()
        .sort(["q", T, I, "event_type"])
        .group_by("q", maintain_order=True)
        .tail(LENGTH)
        .with_columns(
            slot=pl.col(I).cum_count().over("q") - 1,
            action=pl.when(event == MSG).then(3).when(event == "favorite").then(2).otherwise(1),
            age=((cutoff_us - t) / HOUR).log1p(),
            gap=(t.diff().over("q").fill_null(0) / 1e6).log1p(),
        )
    )


def vectors(frame: pl.DataFrame, vocab: pl.DataFrame, matrix: np.ndarray) -> np.ndarray:
    if vocab.is_empty():
        # A sparse snapshot may have no items meeting the session frequency threshold.
        return np.zeros((len(frame), DIM), dtype=np.float16)
    ids = frame.select(ITEM).join(
        vocab, on=ITEM, how="left", maintain_order="left", validate="m:1"
    )["token"]
    result = matrix[ids.fill_null(0).to_numpy()].astype(np.float16)
    result[ids.is_null().to_numpy()] = 0
    return result


def tensors(
    event_log: pl.LazyFrame,
    cutoff_us: int,
    queries: pl.DataFrame,
    rows: pl.DataFrame,
    names: list[str],
    vocab: pl.DataFrame,
    matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    """Both inputs are ordered by query. Within-query candidate order is preserved."""
    if not rows["q"].is_sorted() or not queries["q"].is_sorted():
        raise ValueError("Expected rows sorted by query")
    sizes = rows.group_by("q", maintain_order=True).len()
    if not sizes["q"].equals(queries["q"]) or sizes["len"].max() > WIDTH:
        raise ValueError("Candidate groups do not match queries or exceed padding width")
    counts = sizes["len"].to_numpy().astype(np.int64)
    keys = queries["q"].to_numpy()
    hist = history(event_log, cutoff_us, queries)
    hi = (np.searchsorted(keys, hist["q"].to_numpy()), hist["slot"].to_numpy())
    events = np.zeros((len(queries), LENGTH, DIM + 3), dtype=np.float16)
    events[hi] = np.column_stack(
        [vectors(hist, vocab, matrix), hist.select("action", "age", "gap").to_numpy()]
    )
    past_id = np.zeros((len(queries), LENGTH), dtype=np.int32)
    past_id[hi] = hist[I].to_numpy()
    left = np.cumsum(counts) - counts
    ci = (
        np.repeat(np.arange(len(queries)), counts),
        np.arange(len(rows)) - np.repeat(left, counts),
    )
    item = np.zeros((len(queries), WIDTH), dtype=np.int32)
    item[ci] = rows[I].to_numpy()
    target = np.full((len(queries), WIDTH), -1, dtype=np.int8)
    # Validity is independent of the label. Serving supplies no labels.
    target[ci] = rows["label"].to_numpy() if "label" in rows.columns else 0
    vec = np.zeros((len(queries), WIDTH, DIM), dtype=np.float16)
    vec[ci] = vectors(
        rows.select(PAIR).join(queries.select("q", *G), on="q", maintain_order="left"),
        vocab,
        matrix,
    )
    x = np.zeros((len(queries), WIDTH, len(names)), dtype=np.float16)
    for j, k in enumerate(names):
        col = rows[k].to_numpy()
        x[ci[0], ci[1], j] = np.sign(col) * np.log1p(np.abs(col))
    if not np.isfinite(x).all():
        raise ValueError("Non-finite candidate features")
    return {"event": events, "past": past_id, "item": item, "label": target, "vector": vec, "x": x}
