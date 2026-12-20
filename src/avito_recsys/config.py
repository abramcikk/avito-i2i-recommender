"""Validated recipe shared by training, historical evaluation and batch inference."""

from math import isclose
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

# V5 tensor layout. Changing it requires an explicit model migration.
HISTORY_LENGTH = 32
EMBEDDING_DIM = 64
CANDIDATE_WIDTH = 300
NETWORKS = ("attention", "attention17", "attention91")

type Share = Annotated[float, Field(ge=0, le=1)]
type Seed = Annotated[int, Field(ge=0, lt=2**31)]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class Runtime(Section):
    batch_size: PositiveInt
    torch_threads: PositiveInt
    tree_threads: PositiveInt
    catboost_train_threads: PositiveInt | Literal[-1]
    neural_batch_size: PositiveInt


class Popularity(Section):
    popularity_days: PositiveInt
    favorite_weight: NonNegativeInt
    message_weight: NonNegativeInt


class Graph(Section):
    days: PositiveInt
    gap_minutes: PositiveInt
    session_cap: PositiveInt
    half_life_days: PositiveInt
    smoothing: PositiveInt
    message_boost: NonNegativeInt
    partitions: PositiveInt


class ALS(Section):
    factors: PositiveInt
    regularization: PositiveFloat
    iterations: PositiveInt
    seed: Seed


class UserCF(Section):
    neighbors: PositiveInt
    alternate_neighbors: PositiveInt
    decay: PositiveInt
    favorite: NonNegativeInt
    message: NonNegativeInt
    ridge: PositiveInt


class Retrieval(Section):
    prefix: PositiveInt
    candidates: PositiveInt
    search_limit: PositiveInt
    reserve: NonNegativeInt
    als: ALS
    user_cf: UserCF

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if not 10 <= self.prefix <= self.candidates <= self.search_limit:
            raise ValueError("Expected 10 <= prefix <= candidates <= search_limit")
        if self.candidates > CANDIDATE_WIDTH:
            raise ValueError(f"V5 supports at most {CANDIDATE_WIDTH} candidates")
        return self


class Item2Vec(Section):
    epochs: PositiveInt
    window: PositiveInt
    negatives: PositiveInt
    learning_rate: PositiveFloat
    seed: Seed


class EnsembleWeights(Section):
    binary: Share
    lambdarank: Share
    transformer: Share
    catboost_share: Share

    @model_validator(mode="after")
    def check_total(self) -> Self:
        if not isclose(self.binary + self.lambdarank + self.transformer, 1.0):
            raise ValueError("Ensemble weights must sum to 1")
        return self


class CatBoost(Section):
    depth: Annotated[int, Field(ge=1, le=16)]
    learning_rate: PositiveFloat
    l2_leaf_reg: NonNegativeInt
    iterations: PositiveInt


class LightGBM(Section):
    binary_rounds: PositiveInt
    ranking_rounds: PositiveInt
    num_leaves: Annotated[int, Field(ge=2)]
    learning_rate: PositiveFloat
    min_data_in_leaf: PositiveInt
    lambda_l2: NonNegativeInt
    feature_fraction: Annotated[float, Field(gt=0, le=1)]


class Transformer(Section):
    seeds: list[Seed] = Field(min_length=len(NETWORKS), max_length=len(NETWORKS))
    epochs: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: Annotated[float, Field(ge=0)]
    gradient_clip: PositiveFloat


class Sampling(Section):
    keep_top: PositiveInt
    keep_als: PositiveInt
    negative_stride: PositiveInt


class Training(Section):
    sampling: Sampling
    seed: Seed
    catboost: list[CatBoost] = Field(min_length=1)
    lightgbm: LightGBM
    transformer: Transformer

    @model_validator(mode="after")
    def check_members(self) -> Self:
        if len({model.depth for model in self.catboost}) != len(self.catboost):
            raise ValueError("CatBoost depths must be unique to avoid overwriting checkpoints")
        if len(set(self.transformer.seeds)) != len(NETWORKS):
            raise ValueError("Transformer seeds must be distinct")
        return self


class Config(Section):
    runtime: Runtime
    popularity: Popularity
    graph: Graph
    retrieval: Retrieval
    item2vec: Item2Vec
    ensemble: EnsembleWeights
    training: Training


def load_config(path: Path = Path("config.yaml")) -> Config:
    """Validate the entire recipe before allocating model or dataset memory."""
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    return Config.model_validate(settings)
