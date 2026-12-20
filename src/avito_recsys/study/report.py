"""Ablate frozen predictors without changing candidates or fitting new weights."""

import json
from collections.abc import Iterator
from pathlib import Path
from statistics import median

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from ..config import NETWORKS, Config, load_config
from ..evaluation import evaluate, ranked, recall
from ..events import I, U
from ..ranking.blend import normalize
from ..training.settings import VALID
from .benchmark import CACHE

RESAMPLES = 3000
SEED = 42


def variants(scores: pl.DataFrame, config: Config) -> Iterator[tuple[str, np.ndarray]]:
    """Emit one score vector at a time. Renormalize surviving blocks proportionally."""
    query = scores["q"]
    weights = config.ensemble
    cats = [f"cat{member.depth}" for member in config.training.catboost]
    raw = {name: scores[name].to_numpy() for name in [*cats, "binary", "rank", *NETWORKS]}

    def cat_mean(names):
        return sum(raw[name] for name in names) / len(names)

    def attention(names):
        return normalize(query, np.mean([raw[name] for name in names], axis=0))

    def binary(cat):
        share = weights.catboost_share
        return normalize(query, share * cat + (1 - share) * raw["binary"])

    cat = cat_mean(cats)
    classification = binary(cat)
    rank = normalize(query, raw["rank"])
    neural = attention(NETWORKS)

    def combine(b=classification, r=rank, t=neural):
        terms = [
            (w, x)
            for w, x in zip(
                (weights.binary, weights.lambdarank, weights.transformer), (b, r, t), strict=True
            )
            if x is not None
        ]
        total = sum(w for w, _ in terms)
        if total <= 0:
            raise ValueError("Ablation requires a positive surviving weight")
        return sum(w * x for w, x in terms) / total

    yield "full", combine()
    yield "retrieval", -scores["retrieval_rank"].cast(pl.Int32).to_numpy()
    yield from raw.items()
    yield "cat_mean", cat
    yield "transformer_mean", neural
    yield "binary_block", classification
    yield "without_transformer", combine(t=None)
    yield "without_rank", combine(r=None)
    yield "without_binary_block", combine(b=None)
    yield "without_cat_group", combine(b=normalize(query, raw["binary"]))
    yield "without_binary", combine(b=normalize(query, cat))
    # Cost probes: remove both CPU LightGBMs or keep only the original network.
    yield "without_lightgbm", combine(b=normalize(query, cat), r=None)
    yield "single_network", combine(t=attention(NETWORKS[:1]))
    for name in cats:
        yield f"without_{name}", combine(b=binary(cat_mean([k for k in cats if k != name])))
    for name in NETWORKS:
        yield f"without_{name}", combine(t=attention([k for k in NETWORKS if k != name]))


def per_query(predictions: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Keep the original ideal DCG even when a query has no retrieved positives."""
    counts = truth.group_by("q").agg(pl.col(U).first(), pl.len().alias("targets"))
    hits = (
        predictions.filter(pl.col("rank") <= 10)
        .join(truth, on=["q", I], how="semi")
        .group_by("q")
        .agg((1 / (pl.col("rank") + 1).log(2)).sum().alias("dcg"))
    )
    frame = counts.join(hits, on="q", how="left").fill_null(0).sort("q")
    ideal = np.cumsum(1 / np.log2(np.arange(2, 12)))[frame["targets"].to_numpy().clip(max=10) - 1]
    return frame.select("q", U).with_columns(ndcg=pl.Series(frame["dcg"].to_numpy() / ideal))


def paired_intervals(
    users: np.ndarray, differences: np.ndarray, repeats: int = RESAMPLES
) -> np.ndarray:
    """Resample buyers, preserving every query and its weight within the selected cluster."""
    _, groups = np.unique(users, return_inverse=True)
    counts = np.bincount(groups)
    totals = np.zeros((len(counts), differences.shape[1]))
    np.add.at(totals, groups, differences)
    rng = np.random.default_rng(SEED)
    estimates = []
    with threadpool_limits(limits=1, user_api="blas"):
        for start in range(0, repeats, 64):
            draws = rng.integers(len(counts), size=(min(64, repeats - start), len(counts)))
            multiplicity = np.stack(
                [np.bincount(row, minlength=len(counts)) for row in draws]
            ).astype(float)
            estimates.append((multiplicity @ totals) / (multiplicity @ counts)[:, None])
    return np.quantile(np.vstack(estimates), [0.025, 0.975], axis=0).T


def summarize(folder: Path, config: Config) -> dict:
    scores = pl.read_parquet(folder / "scores.parquet")
    truth = pl.read_parquet(folder / "truth.parquet")
    timing = json.loads((folder / "timing.json").read_text())
    if (
        scores.height != timing["pairs"]
        or scores.select("q", I).unique().height != scores.height
        or truth["q"].n_unique() != timing["queries"]
    ):
        raise ValueError("Inconsistent candidate or query counts")
    timing["median_seconds"] = {
        name: median(times) for name, times in timing["model_seconds"].items()
    }
    reference = ranked(scores, scores["reference"].to_numpy())
    metrics = evaluate(reference, truth, timing["queries"])
    results = {}
    deltas = []
    for name, logits in variants(scores, config):
        predictions = ranked(scores, logits)
        by_query = per_query(predictions, truth)
        values = by_query["ndcg"].to_numpy()
        if name == "full":
            if not predictions.equals(reference) or not np.isclose(
                values.mean(), metrics["ndcg10"]
            ):
                raise ValueError("Reconstructed ensemble diverges from Ensemble.predict")
            baseline = values
            users = by_query[U].to_numpy()
        delta = values - baseline
        deltas.append(delta)
        results[name] = {
            "ndcg10": float(values.mean()),
            "delta_vs_full": float(delta.mean()),
            "hit10": float((values > 0).mean()),
        }
    intervals = paired_intervals(users, np.column_stack(deltas))
    for row, interval in zip(results.values(), intervals, strict=True):
        row["ci95"] = interval.tolist()
    initial = scores.select("q", I, pl.col("retrieval_rank").alias("rank"))
    return {
        "timing": timing,
        "users": int(np.unique(users).size),
        # Ignore last-bit variation in parallel group reductions in the serialized report.
        "retrieval100": round(recall(initial, truth, 100), 12),
        "retrieval300": round(recall(initial, truth, 300), 12),
        "variants": results,
    }


def main() -> None:
    config = load_config()
    report = {
        "bootstrap": {"draws": RESAMPLES, "seed": SEED, "unit": "buyer"},
        "model_bytes": {p.name: p.stat().st_size for p in sorted(Path("models").iterdir())},
        "days": {day: summarize(CACHE / str(day), config) for day in VALID},
    }
    Path("work/ablation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
