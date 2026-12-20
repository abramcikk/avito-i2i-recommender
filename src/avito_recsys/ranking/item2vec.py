"""Session skip-gram with negatives from the same category and region."""

import logging
import time

import numpy as np
import polars as pl
from numba import njit, prange

from avito_recsys.events import DAY, G, I
from avito_recsys.retrieval.graph import sessions

from ..config import EMBEDDING_DIM as DIM
from ..config import Config, Graph

log = logging.getLogger(__name__)


@njit(cache=True, fastmath=True)
def update(source, target, error, label, rate):
    dot = np.float32(0)
    for k in range(DIM):
        dot += source[k] * target[k]
    grad = np.float32(rate * (label - 1 / (1 + np.exp(-dot))))
    for k in range(DIM):
        error[k] += grad * target[k]
        target[k] += grad * source[k]


@njit(cache=True, parallel=True)
def fit_groups(
    tokens, sid, bounds, inputs, outputs, epochs, window, negatives, seed, learning_rate
):
    # Groups have disjoint vocabularies, so workers never update the same parameters.
    for group in prange(len(bounds) - 1):
        np.random.seed(seed + group)
        lo, hi = bounds[group], bounds[group + 1]
        error = np.empty(DIM, dtype=np.float32)
        order = np.arange(lo, hi)
        for epoch in range(epochs):
            rate = learning_rate * (1 - 0.8 * epoch / epochs)
            np.random.shuffle(order)
            for pos in order:
                src = inputs[tokens[pos]]
                radius = np.random.randint(1, window + 1)
                for j in range(max(lo, pos - radius), min(hi, pos + radius + 1)):
                    if j == pos or sid[j] != sid[pos]:
                        continue
                    error.fill(0)
                    update(src, outputs[tokens[j]], error, 1, rate)
                    for _ in range(negatives):
                        neg = tokens[np.random.randint(lo, hi)]
                        if neg != tokens[j]:
                            update(src, outputs[neg], error, 0, rate)
                    for k in range(DIM):
                        src[k] += error[k]


def corpus(history: pl.LazyFrame, cutoff_us: int, config: Graph):
    views = (
        sessions(history, cutoff_us, config)
        .filter(pl.col("first_view").is_not_null())
        .filter(pl.len().over("sid") > 1)
    )
    keys = [*G, I]
    common = views.group_by(keys).len().filter(pl.col("len") >= 3)
    pairs = (
        views.join(common, on=keys, how="semi")
        .filter(pl.len().over("sid") > 1)
        .sort([*G, "sid", "first_view", I])
    )
    vocab = pairs.select(keys).unique().sort(keys).with_row_index("token")
    data = pairs.join(vocab, on=keys, maintain_order="left")
    sizes = data.group_by(G, maintain_order=True).len()["len"].to_numpy()
    return (
        vocab,
        data["token"].to_numpy(),
        data["sid"].to_numpy(),
        np.r_[0, sizes.astype(np.int64).cumsum()],
    )


def fit(history: pl.LazyFrame, day: int, config: Config) -> tuple[pl.DataFrame, np.ndarray]:
    options = config.item2vec
    start = time.perf_counter()
    vocab, tokens, sid, bounds = corpus(history, day * DAY, config.graph)
    log.info(
        "Item2Vec day %d: %d items, %d tokens in %.1fs",
        day,
        len(vocab),
        len(tokens),
        time.perf_counter() - start,
    )
    inputs = (
        np.random.default_rng(options.seed).random((len(vocab), DIM), dtype=np.float32) - 0.5
    ) / DIM
    outputs = np.zeros_like(inputs)
    fit_groups(
        tokens,
        sid,
        bounds,
        inputs,
        outputs,
        options.epochs,
        options.window,
        options.negatives,
        options.seed,
        options.learning_rate,
    )
    inputs /= np.maximum(np.linalg.norm(inputs, axis=1, keepdims=True), 1e-8)
    return vocab, inputs
