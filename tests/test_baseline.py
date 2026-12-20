import numpy as np
import polars as pl
import pytest

from avito_recsys.evaluation import evaluate
from avito_recsys.events import (
    DAY,
    MSG,
    A,
    E,
    G,
    I,
    T,
    U,
    anchors,
    before,
    targets,
)


def test_metrics():
    truth = pl.DataFrame({"q": [1, 1, 2], I: [10, 20, 30]})
    pred = pl.DataFrame({"q": [1, 1, 2], I: [10, 20, 30], "rank": [2, 100, 101]})
    m = evaluate(pred, truth, 3)
    assert m["recall100"] == 0.5
    assert m["hit10"] == 0.5
    assert m["ndcg10"] == pytest.approx(1 / (1 + np.log2(3)) / 2)
    assert m["ndcg10_all"] == pytest.approx(m["ndcg10"] * 2 / 3)


def test_cutoff_and_labels():
    h = pl.DataFrame(
        {
            U: [1] * 8,
            "location_id": [5] * 8,
            I: [3, 2, 1, 2, 3, 4, 5, 6],
            G[0]: [1] * 8,
            G[1]: [1] * 8,
            T: [-DAY // 4, -1, 0, 1, 2, DAY - 1, DAY, 0],
            E: ["view"] * 3 + [MSG] * 5,
        }
    ).lazy()
    q = anchors(before(h, 0), 0)
    assert q[A].to_list() == [2]
    blocked = pl.DataFrame({U: [1], I: [3]})
    assert sorted(targets(h, 0, q, blocked)[I]) == [4, 6]
