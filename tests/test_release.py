"""Keep the checked-in evaluation and ablation results consistent across releases."""

import json
from pathlib import Path

import pytest

from avito_recsys.training.settings import VALID


def report(name):
    return json.loads(Path("reports", name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("day", VALID)
def test_ablation_matches_validation(day):
    baseline = report("validation.json")[str(day)]
    study = report("ablation.json")["days"][str(day)]
    assert study["timing"]["queries"] == baseline["positive_queries"]
    for cutoff in (100, 300):
        key = f"retrieval{cutoff}"
        assert study[key] == pytest.approx(baseline[key], abs=1e-10)
    full = study["variants"]["full"]
    assert full["ndcg10"] == pytest.approx(baseline["ndcg10"], abs=1e-10)
    assert full["hit10"] == pytest.approx(baseline["hit10"], abs=1e-10)
    for result in study["variants"].values():
        assert result["delta_vs_full"] == pytest.approx(result["ndcg10"] - full["ndcg10"])


def test_manifest_covers_all_published_artifacts():
    manifest = json.loads(Path("checksums.json").read_text(encoding="utf-8"))
    models = {path.as_posix() for path in Path("models").iterdir() if path.is_file()}
    assert set(manifest) == models | {"answer.csv", "answer_extra.csv"}
    sizes = report("ablation.json")["model_bytes"]
    assert sizes == {Path(name).name: Path(name).stat().st_size for name in models}
