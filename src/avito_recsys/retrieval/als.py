"""Implicit matrix factorization per region and microcategory."""

import numpy as np
import polars as pl
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from avito_recsys.events import DAY, MSG, A, G, I, U, before, eligible, event, t
from avito_recsys.retrieval.multi import PAIR

FIELDS = ["als_score", "als_cos", "als_anchor", "als_norm", "als_position"]


def interactions(history: pl.LazyFrame, cutoff_us: int) -> pl.DataFrame:
    # Repeated impressions saturate; one favorite/contact is sufficient.
    return (
        before(history, cutoff_us)
        .filter(t >= cutoff_us - 7 * DAY)
        .group_by(*G, U, I)
        .agg(
            (event == "view").sum().clip(0, 5).alias("views"),
            (event == "favorite").any().cast(pl.UInt32).alias("saved"),
            (event == MSG).any().cast(pl.UInt32).alias("sent"),
        )
        .select(
            *G,
            U,
            I,
            (1 + 3 * pl.col("views") + 8 * pl.col("saved") + 12 * pl.col("sent"))
            .cast(pl.Float32)
            .alias("confidence"),
        )
        .collect(engine="streaming")
        .filter(pl.len().over([*G, I]) >= 3)
    )


def indices(keys, values):
    idx = np.searchsorted(keys, values)
    ok = (idx < len(keys)) & (keys[np.minimum(idx, len(keys) - 1)] == values)
    return np.where(ok, idx, -1)


def fit_group(
    events, *, factors=32, regularization=0.1, iterations=8, threads=None, checkpoint=None, seed=42
):
    users, u = np.unique(events[U].to_numpy(), return_inverse=True)
    items, i = np.unique(events[I].to_numpy(), return_inverse=True)
    mat = csr_matrix((events["confidence"].to_numpy(), (u, i)), shape=(len(users), len(items)))
    mat.sort_indices()
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        num_threads=threads or (10 if mat.nnz >= 30000 else 1),
        random_state=seed,
    )

    def capture(iteration, elapsed, loss):
        checkpoint(iteration + 1, users, items, model)

    model.fit(mat, show_progress=False, callback=capture if checkpoint else None)
    return factors_for_scoring(users, items, model)


def factors_for_scoring(users, items, model):
    y = model.item_factors
    norms = np.linalg.norm(y, axis=1)
    normalized = y / np.maximum(norms[:, None], 1e-8)
    return users, items, model.user_factors, y, norms, normalized


def fit_index(history: pl.LazyFrame, cutoff_us: int, queries: pl.DataFrame, **params) -> dict:
    data = interactions(history, cutoff_us).join(queries.select(G).unique(), on=G, how="semi")
    with threadpool_limits(limits=1, user_api="blas"):
        return {
            key: fit_group(events, **params)
            for key, events in data.partition_by(G, as_dict=True).items()
        }


def group_scores(factors, queries, base, limit=220):
    users, items, user_factors, y, norms, normalized = factors
    qid = queries["q"].to_numpy()
    buyer = indices(users, queries[U].to_numpy())
    anchor = indices(items, queries[A].to_numpy())
    # Include original candidates outside ALS top-k so that their scores are available.
    known = base["q"].to_numpy()
    lookup = np.searchsorted(qid, known)
    col = indices(items, base[I].to_numpy())
    valid = (col >= 0) & (buyer[lookup] >= 0)
    out = []
    for start in range(0, len(qid), 128):
        stop = min(start + 128, len(qid))
        select = np.arange(start, stop)
        select = select[buyer[select] >= 0]
        if not len(select):
            continue
        x = user_factors[buyer[select]]
        scores = x @ y.T
        k = min(limit, len(items))
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        left, right = np.searchsorted(known, [qid[start], int(qid[stop - 1]) + 1])
        mask = valid[left:right]
        rows = np.r_[np.repeat(select, k), lookup[left:right][mask]]
        cols = np.r_[order.ravel(), col[left:right][mask]]
        pos = np.r_[
            np.tile(np.arange(1, k + 1, dtype=np.int32), len(select)),
            np.zeros(mask.sum(), dtype=np.int32),
        ]
        dot = scores[np.searchsorted(select, rows), cols]
        cos = dot / np.maximum(
            norms[cols] * np.linalg.norm(user_factors[buyer[rows]], axis=1), 1e-8
        )
        sim = np.einsum("ij,ij->i", normalized[cols], normalized[anchor[rows]])
        out.append(
            pl.DataFrame(
                {
                    "q": qid[rows],
                    I: items[cols],
                    "als_score": dot,
                    "als_cos": cos,
                    "als_anchor": np.where(anchor[rows] >= 0, sim, -2.0),
                    "als_norm": norms[cols],
                    "als_position": pos,
                }
            )
        )
    return out


def batch_scores(
    index: dict,
    queries: pl.DataFrame,
    base: pl.DataFrame,
    blocked: pl.DataFrame,
    *,
    limit: int = 220,
) -> pl.DataFrame:
    groups = queries.sort("q").partition_by(G, as_dict=True)
    original = (
        base.select(PAIR)
        .join(queries.select("q", *G), on="q")
        .sort(PAIR)
        .partition_by(G, as_dict=True)
    )
    parts = []
    with threadpool_limits(limits=1, user_api="blas"):
        for key in original:
            if key in index:
                parts.extend(group_scores(index[key], groups[key], original[key], limit))
    if not parts:
        return (
            base.select(PAIR)
            .head(0)
            .with_columns(pl.lit(0.0, dtype=pl.Float32).alias(k) for k in FIELDS)
        )
    table = pl.concat(parts).unique(PAIR, keep="first")
    return eligible(table.join(queries.select("q", U, A), on="q"), blocked).drop(U, A)


def enrich(rows: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    return rows.join(
        scores, on=PAIR, how="left", validate="1:1", maintain_order="left"
    ).with_columns(pl.col(FIELDS).cast(pl.Float32).fill_null(-2))


def top_list(scores: pl.DataFrame) -> pl.DataFrame:
    return (
        scores.filter(pl.col("als_position") > 0)
        .sort(["q", "als_position", I])
        .select(*PAIR, pl.col(I).cum_count().over("q").alias("rank"))
    )
