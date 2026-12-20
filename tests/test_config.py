"""Invalid recipes should fail before expensive training or inference."""

import pytest
import yaml
from pydantic import ValidationError

from avito_recsys.config import Config, load_config
from avito_recsys.training.trees import lightgbm_params


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("runtime", "batch_size", 0),
        ("runtime", "batch_size", "4000"),
        ("runtime", "unknown_option", 1),
        ("retrieval", "prefix", 301),
        ("retrieval", "search_limit", 250),
        ("retrieval", "candidates", 301),
        ("ensemble", "binary", 0.1),
        ("ensemble", "catboost_share", 1.1),
        ("graph", "half_life_days", 0),
        ("item2vec", "learning_rate", float("nan")),
    ],
)
def test_invalid_options(section, key, value):
    settings = load_config().model_dump()
    settings[section][key] = value
    with pytest.raises(ValidationError) as error:
        Config.model_validate(settings)
    assert error.value.errors()[0]["loc"][0] == section


def test_duplicate_member_would_overwrite_weights():
    settings = load_config().model_dump()
    members = settings["training"]["catboost"]
    members[1]["depth"] = members[0]["depth"]
    with pytest.raises(ValidationError, match="depths must be unique"):
        Config.model_validate(settings)


def test_yaml_errors_include_path(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("invalid: [", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.yaml"):
        load_config(path)


def test_custom_recipe_round_trip(tmp_path):
    settings = load_config().model_dump()
    settings["training"]["lightgbm"]["num_leaves"] = 13
    settings["runtime"]["tree_threads"] = 2
    recipe = tmp_path / "run.yaml"
    recipe.write_text(yaml.safe_dump(settings), encoding="utf-8")
    config = load_config(recipe)
    params = lightgbm_params(config)
    assert params["num_leaves"] == 13
    assert params["num_threads"] == 2
    assert "binary_rounds" not in params
    recipe.write_text(config.model_dump_json(), encoding="utf-8")
    assert load_config(recipe) == config
