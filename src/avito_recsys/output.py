"""Submission contract and deterministic backfill."""

import hashlib
from pathlib import Path

import polars as pl

from avito_recsys.events import A, G, I, U, eligible
from avito_recsys.features.base import ITEM

RID = "request_id"

OUT = "item_ids"


def fill_short(
    queries: pl.DataFrame, top: pl.DataFrame, catalog: pl.DataFrame, blocked: pl.DataFrame
) -> pl.DataFrame:
    """Only underfilled requests need a wider, deterministic catalog lookup."""
    short = queries.join(top.filter(pl.col("rank") == 10).select("q"), on="q", how="anti")
    if short.is_empty():
        return top
    # More than ten blocked or already selected items may precede the next valid ID.
    allowed = eligible(short.select("q", U, A, *G).join(catalog.select(ITEM), on=G), blocked)
    extra = (
        allowed.join(top, on=["q", I], how="anti")
        .sort(["q", I])
        .with_columns(rank=pl.col(I).cum_count().over("q") + 10)
        .filter(pl.col("rank") <= 20)
        .select("q", I, "rank")
    )
    return (
        pl.concat([top, extra])
        .sort(["q", "rank"])
        .with_columns(rank=pl.col(I).cum_count().over("q"))
        .filter(pl.col("rank") <= 10)
    )


def validate(
    path: Path, queries: pl.DataFrame, catalog: pl.DataFrame, blocked: pl.DataFrame
) -> dict[str, int | str]:
    df = pl.read_csv(path, schema={RID: pl.String, OUT: pl.String}).fill_null("")
    with path.open("rb") as stream:
        header = stream.readline().rstrip(b"\r\n")
    if header != b"request_id,item_ids":
        raise ValueError("Unexpected header")
    if not (df[RID].equals(queries[RID]) and df[RID].n_unique() == len(queries)):
        raise ValueError("Incorrect request order or duplicate request")
    if not (df[OUT].str.contains(r"^(?:-?\d+(?: -?\d+){0,9})?$").all()):
        raise ValueError("Malformed recommendation list")
    pairs = (
        df.filter(pl.col(OUT) != "")
        .with_columns(pl.col(OUT).str.split(" ").alias(I))
        .drop(OUT)
        .explode(I)
        .with_columns(pl.col(I).cast(pl.Int32))
        .join(queries.select(RID, "q", U, A, *G), on=RID)
    )
    if pairs.unique(["q", I]).height != pairs.height:
        raise ValueError("Duplicate recommendation")
    if not (pairs.join(catalog.select(ITEM), on=ITEM, how="anti").is_empty()):
        raise ValueError("Item outside active catalog group")
    if eligible(pairs, blocked).height != pairs.height:
        raise ValueError("Anchor or previous contact recommended")
    counts = pairs.group_by("q").len()
    short = queries.join(counts, on="q", how="left").filter(pl.col("len").fill_null(0) < 10)
    if len(short):
        unused = eligible(short.join(catalog.select(ITEM), on=G), blocked).join(
            pairs, on=["q", I], how="anti"
        )
        if not unused.is_empty():
            raise ValueError("Short list with eligible alternatives")
    if path.name == "answer.csv" and path.stat().st_size > 5_000_000:
        raise ValueError("Stepik size limit exceeded")
    return {
        "rows": df.height,
        "short": short.height,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def answers(queries: pl.DataFrame, top: pl.DataFrame) -> pl.DataFrame:
    grouped = (
        top.sort(["q", "rank"])
        .group_by("q")
        .agg(pl.col(I).cast(pl.String).str.join(" ").alias(OUT))
    )
    return (
        queries.select("q", RID)
        .join(grouped, on="q", how="left", maintain_order="left")
        .select(RID, OUT)
    )
