import polars as pl

from avito_recsys.config import Graph, load_config
from avito_recsys.events import DAY, MSG, A, E, G, I, T, U
from avito_recsys.retrieval.graph import build, neighbors, sessions

CFG = Graph.model_validate(
    {
        "days": 7,
        "gap_minutes": 60,
        "session_cap": 32,
        "partitions": 2,
        "half_life_days": 3,
        "smoothing": 10,
        "message_boost": 8,
    }
)


def history(rows):
    return pl.DataFrame(rows, schema=[U, I, T, E, *G], orient="row").lazy()


def test_boundaries_and_direction():
    h = history(
        [
            (1, 9, -12, MSG, 1, 1),
            (1, 1, -11, "view", 1, 1),
            (1, 2, -10, "view", 1, 1),
            (1, 2, -10, "view", 1, 1),
            (1, 2, -8, MSG, 1, 1),
            (1, 3, 0, "view", 1, 1),
            (1, 4, -7, "view", 1, 2),
            (1, 5, -6, "view", 2, 1),
            (2, 6, -5, "view", 1, 1),
            (1, 7, -DAY, "view", 1, 1),
            (1, 1, -2 * DAY, "view", 1, 1),
            (1, 2, -2 * DAY + 1, "view", 1, 1),
            (1, 8, -2, MSG, 1, 1),
        ]
    )
    q = pl.DataFrame({A: [1], G[0]: [1], G[1]: [1]})
    graph = build(h, q, 0, CFG)
    assert graph.sort(I).select(I, "support", "vv", "vm").rows() == [
        (2, 1, 1000, 1000),
        (8, 0, 0, 1000),
    ]
    assert neighbors(graph, "support", CFG)[I].to_list() == [2]
    assert neighbors(graph, "messages", CFG).sort("neighbor_rank")[I].to_list() == [2, 8]


def test_session_cap_and_foreign_users():
    h = history(
        [
            (1, 1, -5, "view", 1, 1),
            (1, 2, -4, "view", 1, 1),
            (1, 3, -3, "view", 1, 1),
            (2, 1, -2, "view", 1, 1),
        ]
    )
    assert sorted(
        sessions(h, 0, CFG.model_copy(update={"session_cap": 2})).group_by("sid").len()["len"]
    ) == [
        1,
        1,
        2,
    ]


def test_normalization_and_ties():
    g = pl.DataFrame(
        {
            A: [1] * 3,
            G[0]: [1] * 3,
            G[1]: [1] * 3,
            I: [3, 2, 4],
            "audience": [10, 10, 2000],
            "vv": [1000, 1000, 2000],
        }
    )
    assert neighbors(g, "decay", CFG).sort("neighbor_rank")[I].to_list() == [2, 3, 4]


def test_local_backfill_and_business_rules():
    from avito_recsys.events import before
    from avito_recsys.retrieval.multi import candidates
    from avito_recsys.retrieval.popularity import local_trends

    h = history(
        [
            (1, 2, -2, "view", 1, 1),
            (1, 3, -1, MSG, 1, 1),
            (1, 4, 0, MSG, 1, 1),
            (2, 5, -2 * DAY, "view", 1, 1),
        ]
    ).with_columns(pl.lit(7).alias("location_id"))
    trends = local_trends(before(h, 0), 0, load_config().popularity)
    assert trends.sort("trend_rank")[I].to_list() == [3, 2]
    q = pl.DataFrame({"q": [0], U: [1], A: [1], G[0]: [1], G[1]: [1]}).with_columns(
        pl.lit(7).alias("location_id")
    )
    personal = q.with_columns(
        pl.lit(6, dtype=pl.Int64).alias(I), pl.lit(1, dtype=pl.UInt32).alias("pos")
    )
    near = pl.DataFrame({G[0]: [1] * 3, G[1]: [1] * 3, A: [1] * 3, I: [1, 6, 9]}).with_row_index(
        "neighbor_rank", offset=1
    )
    pop = pl.DataFrame({G[0]: [1, 1], G[1]: [1, 1], I: [2, 8]}).with_row_index("pos", offset=1)
    blocked = pl.DataFrame({U: [1], I: [3]})
    assert candidates(q, personal, near, pop, blocked, trends)[I].to_list() == [6, 2, 9, 8]
