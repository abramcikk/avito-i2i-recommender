import numpy as np
import polars as pl
import pytest

from avito_recsys.events import MSG, A, G, I, T, U
from avito_recsys.features.sequence import GAP, sequence
from avito_recsys.ranking.blend import normalize
from avito_recsys.training.trees import group_sizes


def test_sessions_and_future_are_separate():
    rows = [
        (1, 9, -GAP - 100000000, "view", 5),
        (1, 6, -9000000, MSG, 5),
        (1, 9, -6000000, "view", 5),
        (1, 7, -4000000, "view", 6),
        (1, 9, -2000000, "favorite", 5),
        (2, 8, -1000000, "view", 5),
        (1, 8, 0, "view", 7),
        (1, 9, 1000000, MSG, 7),
    ]
    h = (
        pl.DataFrame(rows, schema=[U, I, T, "event_type", "location_id"], orient="row")
        .with_columns(pl.lit(1).alias(G[0]), pl.lit(1).alias(G[1]))
        .lazy()
    )
    q = pl.DataFrame({"q": [4], U: [1], A: [7], G[0]: [1], G[1]: [1]})
    pairs = pl.DataFrame({"q": [4, 4], I: [9, 8]})
    x = sequence(h, 0, q, pairs)
    assert x.equals(sequence(h.filter(pl.col(T) < 0), 0, q, pairs))
    assert x["seq_visits"].to_list() == [2, -1]
    assert x["seq_session_views"].to_list() == [1, -1]
    assert x["seq_after_contact"].to_list() == [1, -1]
    assert x["seq_to_anchor_seconds"][0] == 2
    assert x["seq_from_anchor"][0] == 1
    assert x["seq_last_message_match"].to_list() == [1, 1]
    assert x["seq_session_items"][0] == 3
    assert x.select("q", I).equals(pairs)


def test_lambdarank_groups_and_score_scale():
    q = pl.Series("q", [1, 1, 4, 4, 4])
    assert group_sizes(q.to_frame()).tolist() == [2, 3]
    assert np.allclose(normalize(q, np.array([1.0, 3.0, 5.0, 5.0, 5.0])), [-1, 1, 0, 0, 0])
    with pytest.raises(ValueError):
        group_sizes(pl.DataFrame({"q": [1, 2, 1, 2]}))
