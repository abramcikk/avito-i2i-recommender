"""Regression checks for temporal isolation of the fifth submission."""

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from avito_recsys.config import load_config
from avito_recsys.events import (
    DAY,
    MSG,
    E,
    G,
    I,
    T,
    U,
    anchors,
    before,
    targets,
)
from avito_recsys.features.base import LOC, FeatureTables, features
from avito_recsys.features.behavior import behavior
from avito_recsys.features.sequence import sequence
from avito_recsys.ranking.inputs import history
from avito_recsys.ranking.item2vec import corpus
from avito_recsys.retrieval.als import interactions as als_events
from avito_recsys.retrieval.graph import SOURCE, build, neighbors
from avito_recsys.retrieval.multi import PAIR, augment, candidates, evidence, seeds
from avito_recsys.retrieval.popularity import local_trends, personal_history, pool, popular
from avito_recsys.retrieval.user_cf import add_cf, build_index, query, recommend

CFG = load_config().graph
CUT = -DAY


def tables(h):
    past = before(h, CUT)
    q = anchors(past, CUT).filter(pl.col(U) == 1)
    personal, blocked = personal_history(past, q)
    other = seeds(q, personal, CUT)
    graph = build(h, pl.concat([q.select(SOURCE), other.select(SOURCE)]), CUT, CFG)
    near = neighbors(graph, "support", CFG, 200)
    stats = popular(past, CUT, q, load_config().popularity)
    pop = pool(stats, "weighted", 220)
    trends = local_trends(past, CUT, load_config().popularity, 200)
    votes = evidence(other, near)
    pred = candidates(q, personal, near, pop, blocked, trends, votes)
    x = augment(
        features(
            past,
            CUT,
            q,
            pred,
            FeatureTables(
                statistics=stats,
                personal=personal,
                neighbors=near,
                regional=pop,
                trends=trends,
                graph=graph,
            ),
        ),
        votes,
    )
    pairs = x.select(PAIR)
    x = add_cf(x, recommend(h, CUT, q, blocked))
    alt = add_cf(pairs, query(build_index(h, CUT, q, message=1, favorite=1), q, blocked, k=200))
    return (
        x,
        alt,
        behavior(h, CUT, q, pairs),
        sequence(h, CUT, q, pairs),
        history(h, CUT, q),
        als_events(h, CUT).sort([*G, U, I]),
    )


def test_future_changes_targets_but_never_model_inputs():
    past = [
        (u, i, CUT + offset, "view", 1, 1, 1)
        for u in range(1, 6)
        for i, offset in [(11, -100), (12, -70), (13, -50)]
    ]
    past.append((1, 12, CUT - 60, "favorite", 1, 1, 1))
    future = [
        (1, 11, CUT, MSG, 1, 1, 1),
        (1, 12, CUT + 1, "view", 1, 1, 1),
        (2, 11, CUT + 2, "favorite", 1, 1, 1),
        (1, 12, CUT + DAY, MSG, 1, 1, 1),
    ]

    def frame(rows):
        return pl.DataFrame(rows, schema=[U, I, T, E, *G, LOC], orient="row").lazy()

    a, b = frame(past), frame(past + future)
    q = anchors(a, CUT).filter(pl.col(U) == 1)
    _, blocked = personal_history(a, q)
    assert targets(a, CUT, q, blocked).is_empty()
    assert targets(b, CUT, q, blocked)[I].to_list() == [11]
    for left, right in zip(tables(a), tables(b), strict=True):
        assert len(left) > 0
        assert_frame_equal(left, right, check_exact=True)
    for left, right in zip(corpus(a, CUT, CFG), corpus(b, CUT, CFG), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
