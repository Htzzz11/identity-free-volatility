"""Two-call heads for M2 on top of the hierarchical model (models/hier.py).

The body turns one call into a call vector z. The linear head reads
  single  z_t                 one call
  diff    z_t - z_{t-1}       M2: current call minus the previous call of the ticker
  concat  [z_t ; z_{t-1}]     M2c: the same two calls, not subtracted
Used on frozen chunk vectors by scripts/run_m2.py and as the top of the
end-to-end model in models/e2e.py.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data import LABELS
from . import hier

VARIANTS = ("single", "diff", "concat")


def previous_call(frame: pd.DataFrame) -> np.ndarray:
    """Row position of the previous call of the same ticker, -1 for a first call."""
    prev = np.full(len(frame), -1)
    order = frame.reset_index(drop=True).sort_values(["ticker", "date"])
    for _, g in order.groupby("ticker", sort=False):
        idx = g.index.to_numpy()
        prev[idx[1:]] = idx[:-1]
    return prev


class PairModel(nn.Module):
    def __init__(self, dim_in: int, variant: str):
        super().__init__()
        assert variant in VARIANTS, variant
        self.variant = variant
        self.body = hier.HierModel(dim_in)
        d = self.body.head.in_features
        self.head = nn.Linear(2 * d if variant == "concat" else d, len(LABELS))

    def combine(self, z: torch.Tensor, zp: torch.Tensor | None) -> torch.Tensor:
        """z, zp: call vectors of the current and the previous call, (..., d)."""
        if self.variant == "diff":
            z = z - zp
        elif self.variant == "concat":
            z = torch.cat([z, zp], dim=-1)
        return self.head(self.body.drop(z))

    def forward(self, x, pad, cur, prev):
        z = self.body.call_vector(x[cur], pad[cur])
        zp = None if self.variant == "single" else self.body.call_vector(x[prev], pad[prev])
        return self.combine(z, zp)


def predict(model: PairModel, x, pad, idx, prev, batch: int = 64) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x, pad, idx[i:i + batch], prev[idx[i:i + batch]])
                          for i in range(0, len(idx), batch)])


def fit(x, pad, target, prev, tr_idx, va_idx, variant: str, seed: int, *, lr=3e-4,
        weight_decay=0.01, batch=16, epochs=30, patience=5):
    """Train on rows tr_idx, early-stop on rows va_idx. Returns the model, the
    target mean and std, the kept epoch and its val MSE (on the z-scored target)."""
    torch.manual_seed(seed)
    mu, sd = target[tr_idx].mean(0), target[tr_idx].std(0).clamp_min(1e-6)
    z = (target - mu) / sd
    model = PairModel(x.shape[2], variant).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, kept = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            nn.functional.mse_loss(model(x, pad, idx, prev[idx]), z[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val = nn.functional.mse_loss(predict(model, x, pad, va_idx, prev), z[va_idx]).item()
        if val < best - 1e-4:
            best, best_state, bad, kept = val, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), mu, sd, kept, best
