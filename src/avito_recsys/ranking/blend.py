"""Combine binary logits before per-query standardization."""

import polars as pl


def normalize(q, score):
    # LambdaRank scores and binary logits have different ranges.
    data = pl.DataFrame({"q": q, "s": score})
    s = pl.col("s")
    return (
        data.select((s - s.mean().over("q")) / s.std(ddof=0).over("q").clip(1e-8, None))
        .to_series()
        .to_numpy()
    )


def predict(models, x):
    data = x.select(models[0].feature_names_).to_numpy()
    return sum(m.predict(data, prediction_type="RawFormulaVal") for m in models) / len(models)
