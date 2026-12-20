"""Listwise cross-entropy, selecting epochs on the earlier validation window."""

import logging
import time

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from ..config import NETWORKS, Config
from ..ranking.transformer import FIELDS, Ranker, batches, infer
from .settings import CACHE, DAYS, MODELS, VALID

log = logging.getLogger(__name__)


def load(days):
    return {
        key: torch.from_numpy(
            np.concatenate([np.load(CACHE / str(d) / f"{key}.npy", mmap_mode="r") for d in days])
        )
        for key in FIELDS
    }


def denominators(day):
    truth = pl.read_parquet(CACHE / f"truth{day}.parquet")
    sizes = truth.group_by("q").len().sort("q")["len"].to_numpy()
    return np.cumsum(1 / np.log2(np.arange(2, 12)))[np.minimum(sizes, 10) - 1]


def ndcg(logits, y, ideal):
    order = np.argsort(-logits, axis=1, kind="stable")[:, :10]
    hits = np.take_along_axis(y.clip(0), order, axis=1)
    return float(np.mean((hits / np.log2(np.arange(2, 12))).sum(1) / ideal))


def fit(
    train: dict[str, torch.Tensor],
    dev: dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    name: str,
    config: Config,
) -> list[float]:
    options = config.training.transformer
    batch_size = config.runtime.neural_batch_size
    epochs = options.epochs
    learning_rate = options.learning_rate
    torch.manual_seed(seed)
    model = Ranker(train["x"].shape[2])
    # Estimate the scaling from a fixed subset of training requests only.
    sample = train["x"][::32][train["label"][::32] >= 0].float()
    model.center.copy_(sample.mean(0))
    model.scale.copy_(sample.std(0).clamp_min(0.05))
    del sample
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=options.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=min(0.00015, learning_rate / 10)
    )
    ideal = denominators(VALID[0])
    curve = []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train["label"]))
        for batch, y in batches(train, order, device, batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).masked_fill(y < 0, -1e6)
            pos = (y == 1).float()
            loss = (-(F.log_softmax(logits, 1) * pos).sum(1) / pos.sum(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), options.gradient_clip)
            optimizer.step()
        scheduler.step()
        scores = infer(model, dev, device, batch_size)
        metric = ndcg(scores, dev["label"].numpy(), ideal)
        if not curve or metric > max(curve):
            torch.save(model.state_dict(), MODELS / f"{name}.pt")

        curve.append(metric)
        log.info("%s epoch %d: %.6f in %.1fs", name, epoch + 1, metric, time.perf_counter() - start)
    return curve


def train(config: Config) -> dict[str, list[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load(DAYS)
    dev = load([VALID[0]])
    return {
        name: fit(train_data, dev, device, seed, name, config)
        for seed, name in zip(config.training.transformer.seeds, NETWORKS, strict=True)
    }
