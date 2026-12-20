"""Sparse buyer neighborhoods and contact votes."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, diags

from avito_recsys.events import DAY, KEY, MSG, A, G, I, U, before, eligible, event, t
from avito_recsys.retrieval.multi import PAIR

FIELDS = ["cf_score", "cf_contact", "cf_support", "cf_rank"]


def interactions(
    event_log: pl.LazyFrame,
    cutoff_us: int,
    queries: pl.DataFrame,
    *,
    decay=3,
    favorite=2,
    message=3,
) -> pl.DataFrame:
    # A user in two regions has two independent profiles.
    return (
        before(event_log, cutoff_us)
        .filter(t >= cutoff_us - 7 * DAY)
        .join(queries.select(G).unique().lazy(), on=G, how="semi")
        .group_by(*KEY, I)
        .agg(
            (event == "view").sum().clip(0, 4).alias("views"),
            (event == "favorite").any().cast(pl.Float32).alias("save"),
            (event == MSG).any().cast(pl.Float32).alias("contact"),
            ((cutoff_us - t.max()) / DAY).alias("age"),
        )
        .collect(engine="streaming")
        .sort([*KEY, I])
        .with_columns(
            weight=(
                (pl.col("views").sqrt() + favorite * pl.col("save") + message * pl.col("contact"))
                / (1 + pl.col("age") / decay)
            ).cast(pl.Float32)
        )
    )


def truncate(matrix: csr_matrix, k: int) -> None:
    # CSR columns are sorted, so a stable sort resolves ties by buyer ID.
    matrix.sort_indices()
    for lo, hi in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        if hi - lo > k:
            scores = matrix.data[lo:hi]
            scores[np.argsort(-scores, kind="stable")[k:]] = 0
    matrix.eliminate_zeros()


@dataclass
class UserIndex:
    users: pl.DataFrame
    items: pl.DataFrame
    profile: csr_matrix
    transpose: csr_matrix
    weights: csr_matrix
    messages: csr_matrix
    votes: csr_matrix


def build_index(
    event_log: pl.LazyFrame, cutoff_us: int, queries: pl.DataFrame, *, ridge=3, **options
) -> UserIndex:
    events = interactions(event_log, cutoff_us, queries, **options)
    users = events.select(KEY).unique(maintain_order=True).with_row_index("row")
    items = events.select(*G, I).unique(maintain_order=True).with_row_index("col")
    row = events.select(KEY).join(users, on=KEY, maintain_order="left")["row"].to_numpy()
    col = events.select(*G, I).join(items, on=[*G, I], maintain_order="left")["col"].to_numpy()
    shape = (len(users), len(items))

    def matrix(data):
        return csr_matrix((data, (row, col)), shape=shape, dtype=np.float32)

    weights = matrix(events["weight"].to_numpy())
    messages = matrix(events["contact"].to_numpy())
    messages.eliminate_zeros()
    votes = matrix(np.ones(len(events), dtype=np.float32))
    del events
    # Downweight ubiquitous listings. Ridge in the norm shrinks short profiles.
    idf = (1 + np.bincount(weights.indices, minlength=shape[1]) / 20) ** -0.25
    profile = weights.multiply(idf.astype(np.float32)).tocsr()
    norms = np.sqrt(profile.multiply(profile).sum(axis=1).A1 + ridge)
    profile = diags(1 / norms) @ profile
    transpose = profile.T.tocsr()
    return UserIndex(users, items, profile, transpose, weights, messages, votes)


def query(
    index: UserIndex,
    queries: pl.DataFrame,
    blocked: pl.DataFrame,
    k: int = 100,
    limit: int = 500,
    *,
    power: int = 2,
) -> pl.DataFrame:
    queries = queries.join(index.users, on=KEY).sort("q")
    parts = []
    for part in queries.iter_slices(128):
        indices = part["row"].to_numpy()
        sim = index.profile[indices] @ index.transpose
        sim.data[sim.indices == np.repeat(indices, np.diff(sim.indptr))] = 0
        truncate(sim, k)
        sim.data **= power
        scores = (sim @ index.weights).tocoo()
        contacts = sim @ index.messages
        sim.data.fill(1)
        support = sim @ index.votes
        if not scores.nnz:
            continue
        parts.append(
            pl.DataFrame(
                {
                    "q": part["q"].to_numpy()[scores.row],
                    I: index.items[I].to_numpy()[scores.col],
                    "cf_score": scores.data,
                    "cf_contact": np.asarray(contacts[scores.row, scores.col]).ravel(),
                    "cf_support": np.asarray(support[scores.row, scores.col]).ravel(),
                }
            )
        )
    if not parts:
        return pl.DataFrame(
            schema={
                "q": queries.schema["q"],
                I: queries.schema[A],
                **dict.fromkeys(FIELDS, pl.Float32),
            }
        )
    table = pl.concat(parts).join(queries.select("q", U, A), on="q")
    return (
        eligible(table, blocked)
        .drop(U, A)
        .sort(["q", "cf_score", I], descending=[False, True, False])
        .with_columns(cf_rank=pl.col(I).cum_count().over("q").cast(pl.Float32))
        .filter(pl.col("cf_rank") <= limit)
    )


def add_cf(rows: pl.DataFrame, cf: pl.DataFrame) -> pl.DataFrame:
    return rows.join(cf, on=PAIR, how="left", maintain_order="left", validate="1:1").with_columns(
        pl.col(FIELDS).fill_null(-1).cast(pl.Float32)
    )


def recommend(
    event_log: pl.LazyFrame,
    cutoff_us: int,
    queries: pl.DataFrame,
    blocked: pl.DataFrame,
    k: int = 100,
    limit: int = 500,
) -> pl.DataFrame:
    return query(build_index(event_log, cutoff_us, queries), queries, blocked, k, limit)
