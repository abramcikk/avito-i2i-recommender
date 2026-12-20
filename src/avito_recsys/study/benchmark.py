"""Time the release models and save aligned raw scores for paired comparisons."""

import argparse
import gc
import json
import logging
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from ..config import NETWORKS, Config, load_config
from ..events import I, U
from ..ranking.ensemble import Ensemble
from ..ranking.inputs import tensors
from ..ranking.transformer import infer
from ..training.run import snapshot
from ..training.settings import VALID

log = logging.getLogger(__name__)
CACHE = Path("work/ablation")


def benchmark(
    history: pl.LazyFrame, day: int, config: Config, model: Ensemble, repeats: int
) -> None:
    """Score each fixed query-item pair and keep intermediate data outside Git."""
    times = {}
    batch = snapshot(history, day, config, timings=times)
    rows = batch.rows
    query_ids = rows.select("q").unique(maintain_order=True)
    queries = batch.queries.join(query_ids, on="q", how="semi").sort("q")
    scores = rows.select("q", I, "retrieval_rank")
    elapsed = {}
    device = model.device

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def measure(name: str, predict: Callable[[], np.ndarray]) -> pl.Series:
        predict()  # Warm up on the same shape. Never include a cold call in the median.
        runs = []
        for _ in range(repeats):
            sync()
            start = perf_counter()
            values = predict()
            sync()
            runs.append(perf_counter() - start)
        elapsed[name] = runs
        log.info("Day %d %s: %s", day, name, runs)
        return pl.Series(name, values)

    start = perf_counter()
    features = rows.select(model.cat[0].feature_names_).to_numpy()
    times["cat_matrix"] = perf_counter() - start
    for member, tree in zip(config.training.catboost, model.cat, strict=True):
        scores = scores.with_columns(
            measure(
                f"cat{member.depth}",
                lambda tree=tree, features=features: tree.predict(
                    features, prediction_type="RawFormulaVal"
                ),
            )
        )
    del features

    start = perf_counter()
    features = rows.select(model.fields).to_numpy()
    times["lgb_matrix"] = perf_counter() - start
    for name, tree in (("binary", model.binary), ("rank", model.rank)):
        scores = scores.with_columns(
            measure(
                name,
                lambda tree=tree, features=features: tree.predict(
                    features, raw_score=True, num_threads=config.runtime.tree_threads
                ),
            )
        )
    del features

    # Offline queries are sorted by q, retrieval rank and ID in snapshot().
    # No current catalog is consulted, so there is no anchor migration mask.
    start = perf_counter()
    arrays = tensors(batch.state.past, batch.state.cut, queries, rows, model.fields, *batch.vectors)
    data = {key: torch.from_numpy(value) for key, value in arrays.items()}
    valid = arrays["label"] >= 0
    times["neural_inputs"] = perf_counter() - start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for name, network in zip(NETWORKS, model.networks, strict=True):
        scores = scores.with_columns(
            measure(
                name,
                lambda network=network, data=data, valid=valid: infer(
                    network, data, device, config.runtime.neural_batch_size
                )[valid],
            )
        )
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    del arrays, data, valid
    gc.collect()

    # Independent reference, including input conversion, all eight predictors and blending.
    sync()
    start = perf_counter()
    reference = model.predict(batch.state, batch.queries, rows, batch.vectors)
    sync()
    times["ensemble_predict"] = perf_counter() - start
    scores = scores.with_columns(reference=pl.Series(reference))
    folder = CACHE / str(day)
    folder.mkdir(parents=True, exist_ok=True)
    scores.write_parquet(folder / "scores.parquet")
    batch.truth.join(batch.queries.select("q", U), on="q", validate="m:1").write_parquet(
        folder / "truth.parquet"
    )
    result = {
        "seconds": times,
        "model_seconds": elapsed,
        "peak_torch_bytes": peak,
        "queries": len(batch.queries),
        "pairs": len(rows),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    (folder / "timing.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("Day %d complete: %d pairs", day, len(rows))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("public_dataset"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected a positive repeat count")
    config = load_config()
    torch.set_num_threads(config.runtime.torch_threads)
    model = Ensemble(Path("models"), config)
    history = pl.scan_parquet(args.data / "history.parquet")
    for day in VALID:
        benchmark(history, day, config, model, args.repeats)
        gc.collect()


if __name__ == "__main__":
    main()
