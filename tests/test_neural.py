import numpy as np
import polars as pl
import pytest

from avito_recsys.events import G, I, T, U
from avito_recsys.ranking.inputs import DIM, LENGTH, tensors


def test_tensors_use_only_past_and_preserve_missing_items():
    q = pl.DataFrame({"q": [10], U: [11], G[0]: [1], G[1]: [2]})
    rows = pl.DataFrame({"q": [10, 10], I: [-7, 13], "f": [1.0, 0.0]})
    vocab = pl.DataFrame({I: [-7], G[0]: [1], G[1]: [2], "token": [0]})
    h = pl.DataFrame(
        {
            U: [11] * 3,
            I: [-7, 13, -7],
            T: [-1, 0, 1],
            "event_type": ["view", "view", "favorite"],
            G[0]: [1] * 3,
            G[1]: [2] * 3,
        }
    ).lazy()
    matrix = np.ones((1, DIM), dtype=np.float32)
    batch = tensors(h, 0, q, rows, ["f"], vocab, matrix)
    assert batch["past"][0, 0] == -7 and np.all(batch["past"][0, 1:] == 0)
    assert batch["event"][0, 0, DIM] == 1
    assert np.all(batch["vector"][0, 1:] == 0)
    assert batch["label"][0, :3].tolist() == [0, 0, -1]
    assert batch["x"].shape[-1] == 1


def test_padding_and_causality():
    torch = pytest.importorskip("torch")
    from avito_recsys.ranking.transformer import CausalBlock, Ranker

    torch.manual_seed(42)
    layer = CausalBlock().eval()
    x = torch.randn(1, LENGTH, DIM)
    y = x.clone()
    y[:, 2:] = 0
    assert torch.allclose(layer(x)[:, :2], layer(y)[:, :2])
    net = Ranker(3).eval()
    event = torch.zeros(1, LENGTH, DIM + 3)
    event[0, 0, DIM] = 1
    features = torch.randn(1, 3, 3)

    def score():
        return net(
            features,
            event,
            torch.zeros(1, LENGTH),
            torch.ones(1, 3),
            torch.ones(1, 3, DIM),
        )

    before = score()
    features[:, 2] = 100
    assert torch.allclose(before[:, :2], score()[:, :2])
