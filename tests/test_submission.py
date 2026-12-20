import polars as pl
import pytest

from avito_recsys.events import A, G, I, U
from avito_recsys.output import RID, answers, fill_short, validate


def test_submission(tmp_path):
    catalog = pl.DataFrame({I: [1, 2, 3, 4, 5], G[0]: [1] * 5, G[1]: [1, 1, 1, 1, 2]})
    q = pl.DataFrame(
        {RID: ["r1", "r2"], U: [1, 2], A: [1, 5], G[0]: [1, 1], G[1]: [1, 2]}
    ).with_row_index("q")
    blocked = pl.DataFrame({U: [1], I: [3]})
    top = pl.DataFrame({"q": [0], I: [4], "rank": [1]}).cast({"q": pl.UInt32, "rank": pl.UInt32})
    result = answers(q, fill_short(q, top, catalog, blocked))
    assert result.rows() == [("r1", "4 2"), ("r2", None)]
    path = tmp_path / "answer.csv"
    result.write_csv(path)
    assert validate(path, q, catalog, blocked)["short"] == 2
    for bad in ["2", "1 2", "2 3", "4 4", "2 5", "2  4"]:
        path.write_text(f"request_id,item_ids\nr1,{bad}\nr2,\n")
        with pytest.raises(ValueError):
            validate(path, q, catalog, blocked)
