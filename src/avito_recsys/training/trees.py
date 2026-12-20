"""Fit three binary CatBoost models and two LightGBM objectives."""

import gc
import logging
import time

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from catboost import CatBoostClassifier

from ..config import CANDIDATE_WIDTH, Config
from ..retrieval.multi import PAIR
from .settings import CACHE, DAYS, MODELS

log = logging.getLogger(__name__)


def lightgbm_params(config: Config) -> dict:
    """Use the same binning parameters for Dataset construction and training."""
    return {
        **config.training.lightgbm.model_dump(exclude={"binary_rounds", "ranking_rounds"}),
        "num_threads": config.runtime.tree_threads,
        "seed": config.training.seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }


RANK = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "lambdarank_truncation_level": 10,
    "label_gain": [0, 1],
    "lambdarank_norm": True,
}
BINARY = {"objective": "binary", "metric": "binary_logloss"}


def group_sizes(frame: pl.DataFrame) -> np.ndarray:
    if not frame["q"].is_sorted():
        raise ValueError("Queries must be contiguous and sorted")
    sizes = frame.group_by("q", maintain_order=True).len()["len"].to_numpy()
    if sizes.min() < 2 or sizes.max() > CANDIDATE_WIDTH:
        raise ValueError("Invalid group size")
    return sizes


def build(sampled: bool, params: dict) -> tuple[lgb.Dataset, dict]:
    prefix = "binary" if sampled else "list"
    files = [CACHE / f"{prefix}{day}.parquet" for day in DAYS]
    features = [
        name
        for name in pl.read_parquet_schema(files[0])
        if name not in {*PAIR, "weight", "group", "label"}
    ]
    size = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    # Copy one snapshot at a time into a preallocated float32 buffer.
    x = np.empty((size, len(features)), dtype=np.float32, order="F")
    y = np.empty(size, dtype=np.float32)
    weights = np.empty(size, dtype=np.float32) if sampled else None
    groups = []
    start = 0
    for path in files:
        frame = pl.read_parquet(
            path, columns=[*features, "q", "label", "weight" if sampled else "item_id"]
        )
        stop = start + len(frame)
        for j, k in enumerate(features):
            x[start:stop, j] = frame[k].to_numpy()
        y[start:stop] = frame["label"].to_numpy()
        if sampled:
            weights[start:stop] = frame["weight"].to_numpy()
        else:
            # Local q IDs repeat on different days. Never merge across a cutoff.
            groups.append(group_sizes(frame))
        del frame
        start = stop
    group = None if sampled else np.concatenate(groups)
    if start != size or (not sampled and group.sum() != size):
        raise ValueError("Inconsistent training group sizes")
    data = lgb.Dataset(
        x, label=y, feature_name=features, group=group, weight=weights, params=params
    )
    data.construct()
    return data, {
        "features": len(features),
        "rows": size,
        "positives": int(y.sum()),
        "groups": None if sampled else len(group),
    }


def fit(data: lgb.Dataset, stats: dict, name: str, params: dict, iterations: int) -> dict:
    start = time.perf_counter()
    model = lgb.train(
        params,
        data,
        num_boost_round=iterations,
        valid_sets=[data],
        callbacks=[lgb.log_evaluation(100)],
    )
    model.save_model(str(MODELS / f"{name}.txt"))
    gain = dict(
        zip(
            model.feature_name(),
            model.feature_importance(importance_type="gain").tolist(),
            strict=True,
        )
    )
    seconds = round(time.perf_counter() - start, 1)
    log.info("%s: %s (%ss)", name, stats, seconds)
    return {**stats, "iterations": iterations, "seconds": seconds, "gain": gain}


def train(config: Config) -> dict:
    """Fit pointwise models on sampled pairs and LambdaRank on complete lists."""
    reports = {}
    params = lightgbm_params(config)
    options = config.training.lightgbm
    for sampled, name, objective, iterations in [
        (True, "binary_seq", BINARY, options.binary_rounds),
        (False, "rank_seq", RANK, options.ranking_rounds),
    ]:
        data, stats = build(sampled, params)
        reports[name] = fit(data, stats, name, {**params, **objective}, iterations)
        del data
        gc.collect()
    table = pl.concat([pl.read_parquet(CACHE / f"binary{day}.parquet") for day in DAYS])
    names = [
        k
        for k in table.columns
        if k not in {*PAIR, "weight", "group", "label"} and not k.startswith(("seq_", "alt_"))
    ]
    for member in config.training.catboost:
        model = CatBoostClassifier(
            **member.model_dump(),
            random_seed=config.training.seed,
            thread_count=config.runtime.catboost_train_threads,
            allow_writing_files=False,
            verbose=100,
        )
        model.fit(
            table.select(names).to_numpy(),
            table["label"].to_numpy(),
            sample_weight=table["weight"].to_numpy(),
        )
        model.set_feature_names(names)
        model.save_model(str(MODELS / f"hard{member.depth}.cbm"))
    return reports
