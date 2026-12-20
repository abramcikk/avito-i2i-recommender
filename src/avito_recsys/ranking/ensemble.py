"""Frozen ranking models. Training and scoring share the exact feature order."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from catboost import CatBoostClassifier

from ..config import NETWORKS, Config
from ..events import DAY, A, I, T, U, event, t
from ..pipeline import Snapshot
from .blend import normalize, predict
from .inputs import DIM, tensors
from .transformer import Ranker, infer


def historical_anchors(snapshot, queries, events):
    """Identify logged views absent from the current catalog group's history."""
    empty = ~events[:, :, DIM].any(axis=1)
    if not empty.any() or snapshot.active is None:
        return None
    keys = [U, A, T]
    missing = queries.filter(empty).select(*keys, "q")
    logged = (
        snapshot.past.filter((t >= snapshot.cut - 7 * DAY) & (event == "view"))
        .select(U, pl.col(I).alias(A), T)
        .join(missing.lazy(), on=keys, how="semi")
        .collect()
    )
    matched = missing.join(logged, on=keys, how="semi")
    return torch.from_numpy(np.isin(queries["q"].to_numpy(), matched["q"].to_numpy()))


class Ensemble:
    def __init__(self, folder: Path, config: Config) -> None:
        self.runtime = config.runtime
        self.weights = config.ensemble
        depths = [model.depth for model in config.training.catboost]
        self.cat = [CatBoostClassifier().load_model(str(folder / f"hard{k}.cbm")) for k in depths]
        self.binary = lgb.Booster(model_file=str(folder / "binary_seq.txt"))
        self.rank = lgb.Booster(model_file=str(folder / "rank_seq.txt"))
        self.fields = self.binary.feature_name()
        if self.fields != self.rank.feature_name() or any(
            m.feature_names_ != self.cat[0].feature_names_ for m in self.cat
        ):
            raise ValueError("Incompatible feature schemas")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.networks = []
        for name in NETWORKS:
            net = Ranker(len(self.fields))
            net.load_state_dict(
                torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
            )
            self.networks.append(net.to(self.device))

    def predict(
        self,
        snapshot: Snapshot,
        queries: pl.DataFrame,
        frame: pl.DataFrame,
        vectors: tuple[pl.DataFrame, np.ndarray],
    ) -> np.ndarray:
        # Only the padded history branch expects a group-sorted tensor.
        rows = frame.with_row_index("_row").sort(["q", "retrieval_rank", I])
        active = queries.join(rows.select("q").unique(), on="q", how="semi").sort("q")
        arrays = tensors(snapshot.past, snapshot.cut, active, rows, self.fields, *vectors)
        data = {k: torch.from_numpy(v) for k, v in arrays.items()}
        migrated = historical_anchors(snapshot, active, arrays["event"])
        if migrated is not None:
            data["migrated"] = migrated
        valid = arrays["label"] >= 0
        raw = np.mean(
            [
                infer(net, data, self.device, self.runtime.neural_batch_size)[valid]
                for net in self.networks
            ],
            axis=0,
        )
        neural = normalize(rows["q"], raw)[np.argsort(rows["_row"].to_numpy())]
        tree_features = frame.select(self.fields).to_numpy()
        weights = self.weights
        share = weights.catboost_share
        catboost = predict(self.cat, frame)
        lightgbm = self.binary.predict(
            tree_features, raw_score=True, num_threads=self.runtime.tree_threads
        )
        ranking = self.rank.predict(
            tree_features, raw_score=True, num_threads=self.runtime.tree_threads
        )
        binary = share * catboost + (1 - share) * lightgbm
        return (
            weights.binary * normalize(frame["q"], binary)
            + weights.lambdarank * normalize(frame["q"], ranking)
            + weights.transformer * neural
        )
