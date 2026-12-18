"""Hierarchical transcript model: standard training, M1 and M3.

Frozen chunk vectors (models/chunks.py) -> linear projection + sinusoidal
positions -> 2-layer transformer over the chunks of one call -> masked mean
-> call vector -> linear head for the four horizons.

Standard training means the raw log-volatility target, no residual target, no
differencing and no adversary. This is the reference that M1 to M3 are compared
against. Targets are z-scored per horizon with training statistics only.
One model per test quarter, early stopping on val MSE.

M1 (target="residual"): train on v - STPEV, where STPEV is the ticker mean over
the split's history (train + val), and add it back to the output.

M3 (adv_lambda > 0): a ticker classifier (2-layer MLP) reads the call vector
and learns to recover the ticker, while the chunk transformer is pushed to make
that impossible. Two encoder objectives (adv_loss):
  "reverse"    gradient reversal layer (Ganin et al. 2016): the encoder gets
               -lambda times the classifier's cross-entropy gradient. As planned
               in the milestone. It can be satisfied by making the classifier
               confidently wrong (relabeling tickers) without removing identity;
               on synthetic data its train accuracy falls below chance while the
               between-ticker share of the call vectors rises.
  "confusion"  the classifier trains on detached call vectors; the encoder
               minimizes lambda times the cross-entropy between the (frozen)
               classifier's output and the uniform distribution (Tzeng et al. 2015,
               Alvi et al. 2018). Relabeling does not help here.
The weight ramps from 0 to adv_lambda over ramp_epochs (Ganin's schedule), and
early stopping only starts once the ramp is complete, so the kept model is
never one from before the adversary had any effect. With adv_lambda == 0
nothing about training changes.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data import LABELS, Corpus


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity in the forward pass, gradient times -lam in the backward pass."""
    return _GradReverse.apply(x, lam)


def ramp(progress: float, lam_max: float) -> float:
    """Ganin et al. (2016): lam_max * (2 / (1 + exp(-10 p)) - 1), p in [0, 1]."""
    p = min(max(progress, 0.0), 1.0)
    return lam_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)


class HierModel(nn.Module):
    def __init__(self, dim_in: int, d_model: int = 256, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1, n_out: int = 4, n_tickers: int = 0, adv_hidden: int = 256):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim_in, d_model), nn.LayerNorm(d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_out)
        # built last, so the main path starts from the same weights with or without it
        self.adv = (nn.Sequential(nn.Linear(d_model, adv_hidden), nn.ReLU(), nn.Linear(adv_hidden, n_tickers))
                    if n_tickers else None)

    @staticmethod
    def positions(length: int, dim: int, device) -> torch.Tensor:
        pos = torch.arange(length, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
        pe = torch.zeros(length, dim, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    def call_vector(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """x: (B, L, dim_in), pad: (B, L) True where padded."""
        h = self.proj(x)
        h = h + self.positions(h.shape[1], h.shape[2], h.device)
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).to(h.dtype)
        return (h * keep).sum(1) / keep.sum(1)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.call_vector(x, pad)))

    def adversary(self, v: torch.Tensor, lam: float = 0.0) -> torch.Tensor:
        """Ticker logits from call vectors v, through the gradient reversal layer."""
        return self.adv(grad_reverse(v, lam))

    def confusion(self, v: torch.Tensor) -> torch.Tensor:
        """Cross-entropy between the (frozen) adversary's prediction and the uniform
        distribution: the encoder's loss under adv_loss="confusion". The adversary's
        weights get no gradient from it."""
        frozen = {k: p.detach() for k, p in self.adv.named_parameters()}
        logp = torch.log_softmax(torch.func.functional_call(self.adv, frozen, (v,)), dim=1)
        return -logp.mean(1).mean()


def pad_chunks(chunks: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    longest = max(len(c) for c in chunks)
    x = torch.zeros(len(chunks), longest, chunks[0].shape[1])
    pad = torch.ones(len(chunks), longest, dtype=torch.bool)
    for i, c in enumerate(chunks):
        x[i, :len(c)] = torch.from_numpy(c)
        pad[i, :len(c)] = False
    return x, pad


def fit(x, pad, y, tr, va, seed: int, *, lr=3e-4, weight_decay=0.01, batch=16,
        epochs=30, patience=5, tickers: torch.Tensor | None = None, adv_lambda: float = 0.0,
        ramp_epochs: int = 10, adv_loss: str = "reverse") -> tuple[HierModel, torch.Tensor, torch.Tensor]:
    """Train on rows tr, early-stop on rows va. Returns model and target mean/std.

    adv_lambda > 0 turns on the M3 adversary; tickers then holds a class id for
    every row (only the tr rows are used). model.fit_info records the kept epoch
    and its val MSE on the z-scored target."""
    adv = adv_lambda > 0
    if adv and tickers is None:
        raise ValueError("adv_lambda > 0 needs tickers")
    if adv and epochs <= ramp_epochs:
        raise ValueError("epochs must exceed ramp_epochs")
    if adv_loss not in ("reverse", "confusion"):
        raise ValueError(adv_loss)
    torch.manual_seed(seed)
    mu, sd = y[tr].mean(0), y[tr].std(0).clamp_min(1e-6)
    z = (y - mu) / sd
    model = HierModel(x.shape[2], n_tickers=int(tickers.max()) + 1 if adv else 0).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    tr_idx, va_idx = tr.nonzero().squeeze(1), va.nonzero().squeeze(1)
    ramp_steps = max(1, ramp_epochs * math.ceil(len(tr_idx) / batch))
    first_kept = ramp_epochs if adv else 0   # 1-based epoch from which a model may be kept
    best, best_state, bad, best_epoch, step = float("inf"), None, 0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            if adv:
                v = model.call_vector(x[idx], pad[idx])
                lam = ramp(step / ramp_steps, adv_lambda)
                loss = loss_fn(model.head(model.drop(v)), z[idx])
                if adv_loss == "reverse":
                    loss = loss + nn.functional.cross_entropy(model.adversary(v, lam), tickers[idx])
                else:
                    loss = (loss + nn.functional.cross_entropy(model.adv(v.detach()), tickers[idx])
                            + lam * model.confusion(v))
            else:
                loss = loss_fn(model(x[idx], pad[idx]), z[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        if epoch < first_kept:
            continue
        val = _predict(model, x, pad, va_idx, loss_target=z)
        if val < best - 1e-4:
            best, best_state, bad, best_epoch = val, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.fit_info = {"best_epoch": best_epoch, "val_mse": best}
    return model.eval(), mu, sd


def adversary_accuracy(model: HierModel, x, pad, tickers: torch.Tensor, idx: torch.Tensor) -> float:
    """Top-1 accuracy of the model's own (training-time) ticker classifier on rows idx."""
    if model.adv is None:
        return float("nan")
    v = _predict(model, x, pad, idx, vectors=True)
    with torch.no_grad():
        return (model.adv(v).argmax(1) == tickers[idx]).float().mean().item()


def history_mean(corpus: Corpus, hist: np.ndarray) -> np.ndarray:
    """M1 base for every call: its ticker's mean label over the rows in hist
    (the overall mean of hist for a ticker with no history). For a rolling split
    with hist = train | val this equals e2e.stpev_base and the STPEV baseline."""
    h = corpus.frame[hist]
    own = h.groupby("ticker")[LABELS].mean().reindex(corpus.frame["ticker"]).to_numpy(dtype=float)
    return np.where(np.isnan(own), h[LABELS].mean().to_numpy(dtype=float), own)


def ticker_ids(corpus: Corpus) -> np.ndarray:
    return pd.factorize(corpus.frame["ticker"])[0]


def _predict(model, x, pad, idx, loss_target=None, vectors=False, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            out.append(model.call_vector(x[j], pad[j]) if vectors else model(x[j], pad[j]))
    out = torch.cat(out)
    if loss_target is not None:
        return nn.functional.mse_loss(out, loss_target[idx]).item()
    return out


def run(corpus: Corpus, chunks: list[np.ndarray], seed: int, device: torch.device,
        tests: list[str] | None = None, log=print, *, target: str = "raw", adv_lambda: float = 0.0,
        ramp_epochs: int = 10, adv_loss: str = "reverse", info: list | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Rolling-by-quarter predictions, plus the call vectors of every call from
    the model of the last test quarter (for post-hoc probes).

    target "residual" is M1, adv_lambda > 0 is M3 (see the module docstring).
    Predictions are always on the log-volatility scale. If info is a list, one
    dict per quarter is appended (kept epoch, val MSE, adversary accuracy)."""
    if target not in ("raw", "residual"):
        raise ValueError(target)
    x, pad = (t.to(device) for t in pad_chunks(chunks))
    y = torch.as_tensor(corpus.y, dtype=torch.float32, device=device)
    tick = torch.as_tensor(ticker_ids(corpus), device=device)
    out, model = [], None
    for test in tests or list(corpus.splits):
        tr_np, va_np, te_np = corpus.masks(test)
        tr, va, te = (torch.as_tensor(m, device=device) for m in (tr_np, va_np, te_np))
        base = history_mean(corpus, tr_np | va_np) if target == "residual" else None
        yq = y if base is None else y - torch.as_tensor(base, dtype=torch.float32, device=device)
        model, mu, sd = fit(x, pad, yq, tr, va, seed, tickers=tick, adv_lambda=adv_lambda,
                            ramp_epochs=ramp_epochs, adv_loss=adv_loss)
        pred = (_predict(model, x, pad, te.nonzero().squeeze(1)) * sd + mu).cpu().numpy()
        if base is not None:
            pred = (pred + base[te_np]).astype(pred.dtype)   # back to log volatility
        te = te_np
        mse = ((pred - corpus.y[te]) ** 2).mean(axis=0)
        acc = adversary_accuracy(model, x, pad, tick, tr.nonzero().squeeze(1))
        log(f"  {test} n_train={int(tr.sum())} mse={np.round(mse, 3)}"
            + (f" epoch={model.fit_info['best_epoch']} adv_train_acc={acc:.3f}" if adv_lambda > 0 else ""))
        if info is not None:
            info.append({"test": test, **model.fit_info, "adv_train_acc": acc, "test_mse": float(mse.mean())})
        out.append(pd.DataFrame(pred, columns=LABELS).assign(
            call_id=corpus.frame.loc[te, "call_id"].to_numpy(), test=test))
    everyone = torch.arange(len(y), device=device)
    vectors = _predict(model, x, pad, everyone, vectors=True).cpu().numpy()
    return pd.concat(out, ignore_index=True), vectors


def identity_run(corpus: Corpus, chunks: list[np.ndarray], seed: int, device: torch.device,
                 split: tuple[np.ndarray, np.ndarray, np.ndarray], *, target: str = "raw",
                 adv_lambda: float = 0.0, ramp_epochs: int = 10, adv_loss: str = "reverse") -> tuple[np.ndarray, dict]:
    """One model for the identity probe: train on split[0], early-stop on split[1],
    never touch split[2]. Returns call vectors for every call and a dict with the
    kept epoch, val MSE and the model's own adversary accuracy on train and held-out
    calls (the number a post-hoc probe must be compared against)."""
    tr_np, va_np, held_np = split
    x, pad = (t.to(device) for t in pad_chunks(chunks))
    y = torch.as_tensor(corpus.y, dtype=torch.float32, device=device)
    tick = torch.as_tensor(ticker_ids(corpus), device=device)
    if target == "residual":
        y = y - torch.as_tensor(history_mean(corpus, tr_np | va_np), dtype=torch.float32, device=device)
    tr, va, held = (torch.as_tensor(m, device=device) for m in split)
    model, _, _ = fit(x, pad, y, tr, va, seed, tickers=tick, adv_lambda=adv_lambda, ramp_epochs=ramp_epochs,
                      adv_loss=adv_loss)
    everyone = torch.arange(len(y), device=device)
    vectors = _predict(model, x, pad, everyone, vectors=True).cpu().numpy()
    info = {**model.fit_info,
            "adv_train_acc": adversary_accuracy(model, x, pad, tick, tr.nonzero().squeeze(1)),
            "adv_heldout_acc": adversary_accuracy(model, x, pad, tick, held.nonzero().squeeze(1))}
    return vectors, info
