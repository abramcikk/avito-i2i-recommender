"""Exercise the release weights on generated data without the competition dataset."""

from pathlib import Path

import polars as pl
import torch

from avito_recsys.cli import verify_files
from avito_recsys.config import load_config
from avito_recsys.events import DAY, MSG, E, G, I, T, U
from avito_recsys.ranking.ensemble import Ensemble
from avito_recsys.training.run import measure


def test_release_integrity():
    verify_files()


def test_temporal_pipeline():
    events = []
    for day in range(-12, 0):
        for user in range(12):
            for j in range(18):
                ts = (day + 1) * DAY - (30 - j) * 1_000_000
                events.append((user, (user + j + day) % 20, "view", ts, 1, 1, 3))
            events.append((user, (user + day) % 20, MSG, day * DAY + 1_000_000, 1, 1, 3))
    h = pl.DataFrame(events, schema=[U, I, E, T, *G, "location_id"], orient="row").with_columns(
        pl.col(U, I, *G, "location_id").cast(pl.Int32)
    )
    torch.set_num_threads(5)
    config = load_config()
    metrics = measure(h.lazy(), -1, config, Ensemble(Path("models"), config))
    assert metrics["positive_queries"] == 12
    assert 0 < metrics["ndcg10"] <= 1
    assert metrics["retrieval100"] == metrics["retrieval300"] == 1
