"""Regression checks for the fixed-candidate ablation protocol."""

import numpy as np
import polars as pl
import pytest

from avito_recsys.config import NETWORKS, load_config
from avito_recsys.evaluation import evaluate
from avito_recsys.events import I, U
from avito_recsys.study.report import paired_intervals, per_query, variants


def test_query_denominator_includes_missing_candidates():
    truth = pl.DataFrame({"q": [1, 1, 2, 3], I: [10, 11, 12, 13], U: [42, 42, 99, 42]})
    ranked = pl.DataFrame({"q": [1, 2], I: [10, 12], "rank": [2, 11]})
    scores = per_query(ranked, truth)
    assert scores["ndcg"].to_list() == pytest.approx([1 / (np.log2(3) + 1), 0, 0])
    assert scores["ndcg"].mean() == pytest.approx(evaluate(ranked, truth, 3)["ndcg10"])


def test_paired_bootstrap_resamples_whole_buyers():
    # The two signed changes belong to one buyer and cancel on every draw.
    users = np.array([3, 3, 7])
    changes = np.array([[1.0, 0.25], [-1.0, 0.25], [0.0, 0.25]])
    intervals = paired_intervals(users, changes, repeats=101)
    np.testing.assert_allclose(intervals, [[0, 0], [0.25, 0.25]])


def test_exclusion_removes_only_the_selected_model():
    config = load_config()
    names = [*(f"cat{m.depth}" for m in config.training.catboost), "binary", "rank", *NETWORKS]
    scores = pl.DataFrame(
        {"q": [0, 0, 0], "retrieval_rank": [1, 2, 3], **{k: [0.0, 1.0, 2.0] for k in names}}
    )
    original = dict(variants(scores, config))
    baseline = original["full"]
    for name in names:
        changed = dict(variants(scores.with_columns(pl.Series(name, [10.0, -1.0, 2.0])), config))
        assert not np.allclose(baseline, changed["full"])
        np.testing.assert_allclose(changed["without_" + name], original["without_" + name])
    np.testing.assert_allclose(original["without_transformer"], baseline)
    np.testing.assert_allclose(original["without_binary_block"], baseline)
