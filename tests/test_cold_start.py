"""Sparse histories should leave the remaining recommendation sources usable."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from avito_recsys.cli import predict
from avito_recsys.config import load_config
from avito_recsys.events import MSG, A, E, G, I, T, U
from avito_recsys.output import OUT, RID
from avito_recsys.pipeline import Snapshot
from avito_recsys.ranking.ensemble import historical_anchors
from avito_recsys.ranking.inputs import DIM, LENGTH, vectors
from avito_recsys.ranking.inputs import history as recent_history
from avito_recsys.ranking.transformer import Ranker
from avito_recsys.retrieval.graph import build, neighbors

CONFIG = load_config()
LOC = "location_id"


def history(events):
    schema = {
        U: pl.Int32,
        I: pl.Int32,
        E: pl.String,
        T: pl.Int64,
        **dict.fromkeys(G, pl.Int32),
        LOC: pl.Int32,
    }
    return pl.DataFrame(
        [(u, i, action, -2, 1, 1, 3) for u, i, action in events], schema=schema, orient="row"
    )


def export(folder, requests, batch_size=1, *, extended=False):
    subset = requests.head(1) if extended else requests
    subset.write_parquet(folder / "requests.parquet")
    requests.write_parquet(folder / "requests_extra.parquet")
    output = folder / f"batch-{batch_size}"
    args = Namespace(data=folder, models=Path("models"), output=output, full=extended)
    predict(
        args,
        CONFIG.model_copy(
            update={"runtime": CONFIG.runtime.model_copy(update={"batch_size": batch_size})}
        ),
    )
    filename = "answer_extra.csv" if extended else "answer.csv"
    result = pl.read_csv(output / filename, schema={RID: pl.String, OUT: pl.String}).fill_null("")
    assert result[RID].equals(requests[RID])
    return dict(result.rows())


def test_unseen_anchor_preserves_graph_schema():
    h = history([(1, 10, "view"), (1, 11, "view")]).lazy()
    sources = pl.DataFrame({A: [10], G[0]: [1], G[1]: [1]}).cast(pl.Int32)
    cfg = CONFIG.graph
    warm = build(h, sources, 0, cfg)
    cold = build(h, sources.with_columns(pl.lit(99).alias(A)), 0, cfg)
    assert len(warm) == 1
    assert cold.is_empty() and cold.schema == warm.schema
    assert neighbors(cold, "support", cfg).is_empty()


def test_empty_vocabulary_keeps_one_zero_vector_per_candidate():
    frame = history([(1, 10, "view"), (1, 11, "view")])
    result = vectors(frame, frame.head(0), np.empty((0, DIM), dtype=np.float32))
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result, np.zeros((2, DIM)))


@torch.inference_mode()
def test_empty_history_is_neutral_in_mixed_batch():
    model = Ranker(2).eval()
    events = torch.zeros(2, LENGTH, DIM + 3)
    events[1, 0, DIM] = 1
    events[1, 0, 0] = 1
    candidates = torch.ones(2, 2, DIM)
    past = torch.zeros(2, LENGTH, dtype=torch.long)
    items = torch.zeros(2, 2, dtype=torch.long)
    context = model.context(events, candidates, past, items)
    assert torch.isfinite(context).all()
    assert torch.count_nonzero(context[0]) == 0
    assert torch.count_nonzero(context[1]) > 0
    warm = model.context(events[1:], candidates[1:], past[1:], items[1:])
    torch.testing.assert_close(context[1:], warm)


@torch.inference_mode()
def test_reclassified_anchor_is_distinct_from_a_new_buyer():
    # Only the first buyer viewed this anchor at the requested time in a different group.
    log = history([(1, 10, "view"), (2, 10, MSG), (3, 10, "view"), (4, 11, "view")])
    queries = (
        pl.DataFrame(
            {
                U: [1, 2, 3, 4, 5],
                A: [10] * 5,
                T: [-2, -2, -1, -2, -2],
                G[0]: [2] * 5,
                G[1]: [1] * 5,
                LOC: [3] * 5,
            }
        )
        .cast({U: pl.Int32, A: pl.Int32, G[0]: pl.Int32, G[1]: pl.Int32, LOC: pl.Int32})
        .with_row_index("q")
    )
    catalog = queries.select(pl.col(A).alias(I), *G, LOC).unique()
    snapshot = Snapshot(log.lazy(), 0, queries, CONFIG, catalog)
    assert recent_history(snapshot.past, 0, queries).is_empty()
    events = torch.zeros(5, LENGTH, DIM + 3)
    migrated = historical_anchors(snapshot, queries, events.numpy())
    assert migrated.tolist() == [True, False, False, False, False]

    model = Ranker(2).eval()
    candidates = torch.ones(5, 1, DIM)
    past = torch.zeros(5, LENGTH, dtype=torch.long)
    items = torch.ones(5, 1, dtype=torch.long)
    context = model.context(events, candidates, past, items, migrated)
    assert torch.count_nonzero(context[1:]) == 0
    hidden = model.encode(events[:, :, :DIM], past, events[:, :, DIM + 1 :])
    torch.testing.assert_close(context[0, 0, -2], hidden[0, -1].sum())
    assert context[0, 0, -1] == -30_000


@pytest.mark.parametrize(
    ("events", "items", "expected"),
    [
        ([], [10, 12, 11], "11 12"),
        ([], [10], ""),
        ([(2, 12, "view")], [10, 11, 12], "12 11"),
        ([(1, 12, MSG)], [10, 11, 12], "11"),
        ([(2, 10, "view"), (2, 12, "view")], [10, 11, 12], "12 11"),
    ],
    ids=["catalog-only", "no-alternatives", "popularity", "blocked", "graph"],
)
def test_cold_start_export(tmp_path, events, items, expected):
    history(events).write_parquet(tmp_path / "history.parquet")
    catalog = pl.DataFrame(
        {
            I: items + [9, 8],
            G[0]: [1] * len(items) + [1, 2],
            G[1]: [1] * len(items) + [2, 1],
            LOC: [3] * (len(items) + 2),
        }
    ).cast(pl.Int32)
    catalog.write_parquet(tmp_path / "catalog.parquet")
    requests = pl.DataFrame({RID: ["r"], U: [1], A: [10], "anchor_view_offset_us": [-1]}).cast(
        {U: pl.Int32, A: pl.Int32}
    )
    assert export(tmp_path, requests) == {"r": expected}


def test_mixed_requests_match_individual_exports(tmp_path):
    """A query without candidates must not shift scores to the next buyer."""
    events = [(user, item, "view") for user in (1, 2, 3) for item in (10, 11, 12)]
    history(events).write_parquet(tmp_path / "history.parquet")
    catalog = pl.DataFrame(
        {
            I: [10, 11, 12, 13, 20],
            G[0]: [1, 1, 1, 1, 2],
            G[1]: [1] * 5,
            LOC: [3] * 5,
        }
    ).cast(pl.Int32)
    catalog.write_parquet(tmp_path / "catalog.parquet")
    requests = pl.DataFrame(
        {
            RID: ["warm", "empty", "cold"],
            U: [1, 99, 99],
            A: [10, 20, 13],
            "anchor_view_offset_us": [-1] * 3,
        }
    ).cast({U: pl.Int32, A: pl.Int32})

    mixed = export(tmp_path, requests, batch_size=3)
    assert mixed == export(tmp_path, requests.reverse(), batch_size=1)
    assert mixed == export(tmp_path, requests, batch_size=2, extended=True)
    assert mixed["empty"] == ""
    assert set(mixed["warm"].split()) == {"11", "12", "13"}
    assert set(mixed["cold"].split()) == {"10", "11", "12"}
