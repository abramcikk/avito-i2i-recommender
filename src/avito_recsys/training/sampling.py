"""Sample negatives for binary models, preserving plausible competitors."""

import polars as pl

from ..config import Training
from ..retrieval.multi import PAIR
from .settings import DAYS


def group_rows(rows: pl.DataFrame, day: int) -> pl.DataFrame:
    # Local query indices repeat across days. Keep each snapshot in a disjoint range.
    return rows.with_columns(group=pl.col("q").cast(pl.Int64) + (-day) * 2**32)


def sample(rows: pl.DataFrame, day: int, training: Training) -> pl.DataFrame:
    """Always keep positives and hard negatives. Reweight sampled negatives by inverse probability."""
    if day not in DAYS:
        raise ValueError("Invalid training cutoff")
    sampling = training.sampling
    als = pl.col("als_position")
    hard = (
        (pl.col("label") == 1)
        | (pl.col("retrieval_rank") <= sampling.keep_top)
        | als.is_between(1, sampling.keep_als)
    )
    take = pl.struct(PAIR).hash(seed=training.seed - day) % sampling.negative_stride == 0
    return (
        group_rows(rows.filter(hard | take), day)
        .with_columns(
            weight=pl.when(hard).then(1.0).otherwise(sampling.negative_stride).cast(pl.Float32)
        )
        .sort(["group", "item_id"])
    )
