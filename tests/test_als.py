import numpy as np
import polars as pl

from avito_recsys.events import DAY, MSG, A, E, G, I, T, U
from avito_recsys.retrieval.als import FIELDS, batch_scores, enrich, fit_index, interactions


def history():
    data = [(u, i, -i, "view", 1) for u in range(1, 6) for i in [1, 2, 3, 4]]
    data.extend(
        [
            (1, 2, -20, "favorite", 1),
            (1, 3, -10, MSG, 1),
            (1, 1, 0, MSG, 1),
            (1, 1, -7 * DAY - 1, "favorite", 1),
            (7, 5, -2, "view", 1),
            (1, 2, -30, "view", 2),
        ]
    )
    return (
        pl.DataFrame(data, schema=[U, I, T, E, G[0]], orient="row")
        .with_columns(pl.lit(1).alias(G[1]))
        .lazy()
    )


def test_confidence_and_cutoff():
    result = interactions(history(), 0)
    assert result.height == 20
    assert result.filter(pl.col(U) == 1).sort(I)["confidence"].to_list() == [4, 12, 16, 4]


def test_als_filters_and_cold_start():
    q = pl.DataFrame({"q": [0, 1], U: [1, 7], A: [1, 5], G[0]: [1, 1]}).with_columns(
        pl.lit(1).alias(G[1])
    )
    base = pl.DataFrame({"q": [0, 0, 1], I: [2, 4, 2]})
    blocked = pl.DataFrame({U: [1], I: [3]})
    scores = batch_scores(fit_index(history(), 0, q), q, base, blocked)
    assert scores.sort(I)[I].to_list() == [2, 4]
    assert np.isfinite(scores.select(FIELDS).to_numpy()).all()
    assert enrich(base, scores)["als_position"][-1] == -2


def test_checkpoint_matches_independent_fit():
    from avito_recsys.retrieval.als import fit_group

    data = interactions(history(), 0)
    saved = {}

    def checkpoint(step, users, items, model):
        saved[step] = model.user_factors.copy(), model.item_factors.copy()

    fit_group(data, factors=16, iterations=4, regularization=1.0, threads=1, checkpoint=checkpoint)
    _, _, x, y, _, _ = fit_group(data, factors=16, iterations=2, regularization=1.0, threads=1)
    assert x.shape == (5, 16)
    np.testing.assert_array_equal(saved[2][0], x)
    np.testing.assert_array_equal(saved[2][1], y)


def test_unknown_anchor_keeps_known_buyers_als_recommendations():
    queries = pl.DataFrame({"q": [0], U: [1], A: [99], G[0]: [1]}).with_columns(
        pl.lit(1).alias(G[1])
    )
    base = pl.DataFrame({"q": [0], I: [2]})
    blocked = pl.DataFrame({U: [1], I: [3]})
    index = fit_index(history(), 0, queries)
    scores = batch_scores(index, queries, base, blocked)
    assert sorted(scores[I]) == [1, 2, 4]
    assert (scores["als_anchor"] == -2).all()
    assert np.isfinite(scores["als_score"].to_numpy()).all()
