import polars as pl

from avito_recsys.events import MSG, A, G, I, T, U
from avito_recsys.retrieval.fusion import extend
from avito_recsys.retrieval.user_cf import recommend


def test_temporal_neighbors():
    rows = [
        (1, 10, "view", -3, 1),
        (1, 11, "view", -2, 1),
        (2, 10, "view", -4, 1),
        (2, 20, MSG, -1, 1),
        (2, 21, "view", -1, 1),
        (2, 30, "view", 0, 1),
        (2, 31, "view", 1, 1),
        (3, 10, "view", -4, 2),
        (3, 32, "view", -3, 2),
        (4, 33, "view", -2, 1),
    ]
    h = (
        pl.DataFrame(rows, schema=[U, I, "event_type", T, G[0]], orient="row")
        .with_columns(pl.lit(1).alias(G[1]))
        .lazy()
    )
    q = pl.DataFrame({"q": [0], U: [1], A: [10], G[0]: [1], G[1]: [1]})
    blocked = pl.DataFrame({U: [1], I: [21]})
    result = recommend(h, 0, q, blocked)
    assert result[I].to_list() == [20]
    assert result["cf_contact"][0] > 0
    assert result["cf_support"][0] == 1
    assert recommend(h.filter(pl.col(U) == 1), 0, q, blocked).is_empty()


def test_expansion_preserves_prefix_and_skips_overlaps():
    base = pl.DataFrame({"q": [0, 0, 1], I: [5, 4, 8], "rank": [1, 2, 1]})
    extra = pl.DataFrame({"q": [0, 0, 0, 1], I: [4, 7, 3, 9], "rank": [1, 3, 2, 1]})
    result = extend(base, extra, 3).sort(["q", "rank"])
    assert result[I].to_list() == [5, 4, 3, 8, 9]


def test_expanded_pool_keeps_first_200_and_limits_als_features():
    from avito_recsys.retrieval.fusion import expand_cf, original_positions

    source = pl.DataFrame({"q": [0] * 500, I: range(500), "rank": range(1, 501)}).with_columns(
        pl.col("rank").cast(pl.UInt32)
    )
    links = pl.DataFrame({"q": [0] * 500, I: range(500, 1000), "cf_rank": range(1, 501)})
    result = expand_cf(source.head(200), source, links, 300)
    assert result.height == result[I].n_unique() == 300
    assert result.head(200).equals(source.head(200))
    assert result[I].max() >= 500
    scores = pl.DataFrame({"als_position": [0, 1, 220, 221, 500]})
    assert original_positions(scores)["als_position"].to_list() == [0, 1, 220, 0, 0]
