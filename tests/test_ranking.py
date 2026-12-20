import numpy as np
import polars as pl
import pytest

from avito_recsys.evaluation import ranked
from avito_recsys.events import DAY, E, G, I, T, U, before
from avito_recsys.features.base import item_features
from avito_recsys.ranking.blend import normalize
from avito_recsys.training.sampling import group_rows


def test_group_ids_do_not_collide():
    rows = pl.DataFrame({"q": [0, 0, 1]})
    x = pl.concat([group_rows(rows, d) for d in [-5, -3]])
    assert x["group"].n_unique() == 4
    assert x["group"][0] == x["group"][1]


def test_ties_and_invalid_scores():
    rows = pl.DataFrame({"q": [0, 0, 1], I: [4, -1, 8]})
    assert ranked(rows, np.ones(3)).rows() == [(0, -1, 1), (0, 4, 2), (1, 8, 1)]
    with pytest.raises(ValueError):
        ranked(rows, np.array([1.0, np.nan, 2.0]))


def test_constant_scores_and_singletons_have_neutral_contribution():
    queries = pl.Series("q", [0, 0, 1, 2, 2])
    scores = np.array([7.0, 7.0, 42.0, 2.0, 6.0])
    np.testing.assert_allclose(normalize(queries, scores), [0, 0, 0, -1, 1])


def test_historical_item_windows():
    h = pl.DataFrame(
        {
            T: [-8 * DAY, -DAY, -1, 0],
            E: ["view"] * 4,
            U: [1, 2, 3, 4],
            I: [1] * 4,
            G[0]: [3] * 4,
            G[1]: [4] * 4,
            "location_id": [5, 6, 7, 8],
        }
    )
    items = h.select(*G, I).unique()
    f = item_features(before(h.lazy(), 0), items, 0)
    assert f.select("audience7", "views_24h", "views_1h", "last_location").rows() == [(2, 2, 1, 7)]
