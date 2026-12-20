import polars as pl
import pytest

from avito_recsys.config import load_config
from avito_recsys.training.sampling import sample


def test_sampling():
    training = load_config().training
    rows = pl.DataFrame(
        {
            "q": [1] * 1000 + [2],
            "item_id": range(1001),
            "retrieval_rank": range(1, 1002),
            "als_position": [0] * 998 + [10, 0, 0],
            "label": [0] * 999 + [1, 0],
        }
    )
    result = sample(rows, -3, training)
    assert result.equals(sample(rows, -3, training))
    required = set(range(15)) | {998, 999}
    assert set(result.filter(pl.col("weight") == 1)["item_id"]) == required
    assert result.filter(pl.col("weight") == 10).height > 0
    assert result["label"].sum() == 1
    assert set(result["group"]).isdisjoint(sample(rows, -4, training)["group"])
    with pytest.raises(ValueError):
        sample(rows, -2, training)
