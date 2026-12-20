"""Causal history encoder and candidate scoring network."""

import torch
from torch import nn
from torch.nn import functional as F

from .inputs import DIM, LENGTH

FIELDS = ("x", "label", "event", "past", "item", "vector")


class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.out = nn.Linear(DIM, DIM)
        self.ff = nn.Sequential(
            nn.LayerNorm(DIM), nn.Linear(DIM, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, DIM)
        )

    def forward(self, x):
        b, l, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, l, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, l, DIM))
        return x + self.ff(x)


class Ranker(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.pos = nn.Embedding(LENGTH, DIM)
        self.act = nn.Embedding(4, DIM)
        self.time = nn.Linear(2, DIM)
        self.encoder = nn.Sequential(CausalBlock(), CausalBlock(), nn.LayerNorm(DIM))
        self.pool = nn.Linear(DIM, 4)
        width = features + 10
        self.scorer = nn.Sequential(
            nn.Linear(width, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def encode(self, emb, action, timing):
        order = torch.arange(emb.size(1), device=emb.device)
        token = emb * 8 + self.act(action) + self.pos(order) + self.time(timing / 5)
        return self.encoder(token)

    def context(self, event, vector, past, item, migrated=None):
        action = event[:, :, DIM].long()
        valid = action > 0
        length = valid.sum(1)
        emb = event[:, :, :DIM].float()
        hidden = self.encode(emb, action, event[:, :, DIM + 1 :].float())
        empty = length == 0
        last_index = length.clamp_min(1) - 1
        if migrated is not None:
            # V5 used the final padded state and masked maximum for reclassified anchors.
            last_index = last_index.masked_fill(empty & migrated, hidden.size(1) - 1)
            empty = empty & ~migrated
        last = hidden[torch.arange(len(event), device=event.device), last_index]
        # All dot products use vectors from the same historical snapshot.
        weights = (
            self.pool(hidden + last[:, None, :])
            .float()
            .masked_fill(~valid[:, :, None], -1e4)
            .softmax(1)
        )
        sim = vector.float() @ emb.transpose(1, 2)
        same = (item[:, :, None] == past[:, None, :]) & valid[:, None, :]
        pooled = sim @ weights
        repeated = same.float() @ weights
        score = vector.float() @ last.unsqueeze(-1)
        best = sim.masked_fill(~valid[:, None, :], -1e4).amax(2, keepdim=True)
        context = torch.cat([pooled * 4, repeated * 5, score, best * 3], 2).float()
        # No history means no similarity evidence, including the masked maximum.
        return context.masked_fill(empty[:, None, None], 0)

    def forward(self, x, event, past, item, vector, migrated=None):
        x = ((x.float() - self.center) / self.scale).clamp(-6, 6)
        x = torch.cat([x, self.context(event, vector, past, item, migrated)], -1)
        return self.scorer(x).squeeze(-1).float()


def batches(data, order, device, batch_size: int):
    for idx in order.split(batch_size):
        batch = {key: torch.index_select(arr, 0, idx).to(device) for key, arr in data.items()}
        y = batch.pop("label")
        yield batch, y


def infer(model, data, device, batch_size: int):
    model.eval()
    out = []
    with torch.inference_mode():
        for batch, y in batches(data, torch.arange(len(data["label"])), device, batch_size):
            out.append(model(**batch).masked_fill(y < 0, -1e6).cpu())
    return torch.cat(out).numpy()
