"""Build independent chronological snapshots using the inference feature pipeline."""

import argparse
import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from ..config import Config
from ..evaluation import evaluate, ranked, recall
from ..events import DAY, MSG, I, U, anchors, before, event, targets
from ..pipeline import Snapshot
from ..ranking.ensemble import Ensemble
from ..ranking.inputs import tensors
from ..ranking.item2vec import fit
from ..retrieval.multi import PAIR
from . import neural, trees
from .sampling import sample
from .settings import CACHE, DAYS, MODELS, VALID

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HistoricalBatch:
    state: Snapshot
    queries: pl.DataFrame
    rows: pl.DataFrame
    vectors: tuple[pl.DataFrame, np.ndarray]
    truth: pl.DataFrame
    total_queries: int


def snapshot(
    history: pl.LazyFrame, day: int, config: Config, *, timings: dict[str, float] | None = None
) -> HistoricalBatch:
    """Construct model inputs using past events only. Labels define the evaluation cohort."""
    start = perf_counter()
    cutoff_us = day * DAY
    past = before(history, cutoff_us)
    all_queries = anchors(past, cutoff_us)
    blocked = past.filter(event == MSG).select(U, I).unique().collect()
    truth = targets(history, cutoff_us, all_queries, blocked)
    # NDCG is defined for nonempty targets. Never filter on a retrieval hit here.
    queries = all_queries.join(truth, on="q", how="semi").sort("q")
    selected = perf_counter()
    state = Snapshot(past, cutoff_us, queries, config)
    indexed = perf_counter()
    rows = pl.concat(
        [state.materialize(batch) for batch in queries.iter_slices(config.runtime.batch_size)]
    )
    rows = rows.sort(["q", "retrieval_rank", I])
    materialized = perf_counter()
    vectors = fit(past, day, config)
    if timings is not None:
        timings.update(
            queries_and_labels=selected - start,
            indexes=indexed - selected,
            candidates_and_features=materialized - indexed,
            item2vec=perf_counter() - materialized,
        )
    return HistoricalBatch(state, queries, rows, vectors, truth, len(all_queries))


def prepare(history: pl.LazyFrame, day: int, config: Config) -> None:
    log.info("Preparing training snapshot %d", day)
    batch = snapshot(history, day, config)
    queries, rows, truth = batch.queries, batch.rows, batch.truth
    past, cutoff_us, vectors = batch.state.past, batch.state.cut, batch.vectors
    # Release the retrieval indexes before joining labels and allocating padded tensors.
    del batch
    fields = [k for k in rows.columns if k not in PAIR]
    rows = rows.join(
        truth.with_columns(label=pl.lit(1)),
        on=PAIR,
        how="left",
        validate="1:1",
        maintain_order="left",
    ).with_columns(pl.col("label").fill_null(0))
    if day in DAYS:
        sample(rows, day, config.training).write_parquet(CACHE / f"binary{day}.parquet")
        # A constant-label list supplies no useful pairwise preference.
        rows = rows.filter(pl.col("label").max().over("q") != pl.col("label").min().over("q"))
        queries = queries.join(rows.select("q"), on="q", how="semi")
    rows.write_parquet(CACHE / f"list{day}.parquet")
    truth.write_parquet(CACHE / f"truth{day}.parquet")
    folder = CACHE / str(day)
    folder.mkdir(exist_ok=True)
    for name, value in tensors(past, cutoff_us, queries, rows, fields, *vectors).items():
        np.save(folder / f"{name}.npy", value)


def measure(
    history: pl.LazyFrame, day: int, config: Config, model: Ensemble
) -> dict[str, float | int]:
    batch = snapshot(history, day, config)
    rows, truth = batch.rows, batch.truth
    initial = rows.select(*PAIR, pl.col("retrieval_rank").alias("rank"))
    predictions = ranked(rows, model.predict(batch.state, batch.queries, rows, batch.vectors))
    metrics = evaluate(predictions, truth, batch.total_queries)
    metrics["retrieval100"] = recall(initial, truth, 100)
    metrics["retrieval300"] = recall(initial, truth, 300)
    log.info("Day %d: %s", day, metrics)
    return metrics


def run(args: argparse.Namespace, config: Config) -> None:
    torch.set_num_threads(config.runtime.torch_threads)
    history = pl.scan_parquet(args.data / "history.parquet")
    Path("work").mkdir(exist_ok=True)
    if args.command == "train":
        CACHE.mkdir(parents=True, exist_ok=True)
        MODELS.mkdir(parents=True, exist_ok=True)
        for day in (*DAYS, VALID[0]):
            prepare(history, day, config)
            gc.collect()
        report = {"trees": trees.train(config), "neural": neural.train(config)}
        (MODELS / "recipe.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")
    else:
        model = Ensemble(args.models, config)
        report = {d: measure(history, d, config, model) for d in VALID}
    Path(f"work/{args.command}.json").write_text(json.dumps(report, indent=2))
