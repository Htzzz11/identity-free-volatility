"""M2 (differencing) and its control on the frozen hierarchical model, DEC 2021-2023.

Every variant trains the same hierarchical encoder (models/hier.py) on the residual
target v - STPEV and adds STPEV back, so the numbers sit next to M1. They differ
only in what the linear head reads:
  single  z_t                 one call (M1 on the frozen model, same rows as below)
  diff    z_t - z_{t-1}       M2: current call minus the previous call of the ticker
  concat  [z_t ; z_{t-1}]     M2c: the same two calls, not subtracted
z_t and z_{t-1} come from the same encoder and both receive gradients. Calls with
no previous call (a ticker's first call) are dropped from train and val for all
three variants, so the three see the same rows; every test call has a previous one.
H3 holds only if diff beats concat on residual MSE and rho_within.

  .venv/bin/python scripts/run_m2.py                      # 3 variants x 3 seeds
  .venv/bin/python scripts/run_m2.py --seeds 9 --only 2021Q1 --smoke
Writes results/analysis/m2_frozen/<variant>_seed<k>.parquet and table.md.
A finished (variant, seed) is skipped on rerun.
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.baselines.mlp import pick_device
from identity_free_volatility.data import LABELS
from identity_free_volatility.models import chunks, hier
from identity_free_volatility.paths import RESULTS

YEARS = (2021, 2022, 2023)
VARIANTS = ("single", "diff", "concat")
OUT = RESULTS / "analysis" / "m2_frozen"


def previous_call(frame: pd.DataFrame) -> np.ndarray:
    """Row index of the previous call of the same ticker, -1 for a first call."""
    prev = np.full(len(frame), -1)
    order = frame.reset_index(drop=True).sort_values(["ticker", "date"])
    for _, g in order.groupby("ticker", sort=False):
        idx = g.index.to_numpy()
        prev[idx[1:]] = idx[:-1]
    return prev


def stpev_base(corpus, test: str) -> np.ndarray:
    tr, va, _ = corpus.masks(test)
    hist = corpus.frame[tr | va]
    own = hist.groupby("ticker")[LABELS].mean().reindex(corpus.frame["ticker"]).to_numpy(dtype=float)
    return np.where(np.isnan(own), hist[LABELS].mean().to_numpy(dtype=float), own)


class PairModel(nn.Module):
    def __init__(self, dim_in: int, variant: str):
        super().__init__()
        self.variant = variant
        self.body = hier.HierModel(dim_in)
        d = self.body.head.in_features
        self.head = nn.Linear(2 * d if variant == "concat" else d, len(LABELS))

    def forward(self, x, pad, cur, prev):
        z = self.body.call_vector(x[cur], pad[cur])
        if self.variant != "single":
            zp = self.body.call_vector(x[prev], pad[prev])
            z = z - zp if self.variant == "diff" else torch.cat([z, zp], dim=1)
        return self.head(self.body.drop(z))


def predict(model, x, pad, idx, prev, batch=64):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x, pad, idx[i:i + batch], prev[idx[i:i + batch]])
                          for i in range(0, len(idx), batch)])


def fit(x, pad, resid, prev, tr_idx, va_idx, variant, seed, *, lr=3e-4, weight_decay=0.01,
        batch=16, epochs=30, patience=5):
    torch.manual_seed(seed)
    mu, sd = resid[tr_idx].mean(0), resid[tr_idx].std(0).clamp_min(1e-6)
    z = (resid - mu) / sd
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


def run(corpus, x, pad, prev, tests, variant, seed, device, log):
    y = corpus.y
    prev_t = torch.as_tensor(prev, device=device)
    has_prev = prev >= 0
    out = []
    for test in tests:
        tr, va, te = corpus.masks(test)
        assert has_prev[te].all(), f"{test}: a test call has no previous call"
        base = stpev_base(corpus, test)
        resid = torch.as_tensor(y - base, dtype=torch.float32, device=device)
        tr_idx = torch.as_tensor(np.flatnonzero(tr & has_prev), device=device)
        va_idx = torch.as_tensor(np.flatnonzero(va & has_prev), device=device)
        te_idx = torch.as_tensor(np.flatnonzero(te), device=device)
        model, mu, sd, kept, val = fit(x, pad, resid, prev_t, tr_idx, va_idx, variant, seed)
        pred = (predict(model, x, pad, te_idx, prev_t) * sd + mu).cpu().numpy() + base[te]
        mse = ((pred - y[te]) ** 2).mean(axis=0)
        log(f"  {test} n_train={len(tr_idx)} n_val={len(va_idx)} epoch {kept} val {val:.4f} "
            f"mse={np.round(mse, 3)} mean {mse.mean():.3f}")
        out.append(pd.DataFrame(pred, columns=LABELS).assign(
            call_id=corpus.frame.loc[te, "call_id"].to_numpy(), test=test))
    return pd.concat(out, ignore_index=True)


def ticker_share(corpus, preds):
    p = preds.set_index("call_id")
    t = corpus.frame.set_index("call_id").loc[p.index, "ticker"]

    def share(v):
        m = v.groupby(t).transform("mean")
        return ((m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()
    return float(np.mean([share(p[c]) for c in LABELS]))


def table(corpus, tests) -> str:
    ref = historical.stpev(corpus)
    rows = [{"model": "stpev", "seeds": 1, **evaluate._score(corpus, ref, ref, tests),
             "ticker_share": ticker_share(corpus, ref[ref["test"].isin(tests)]), "mse_std": 0.0}]
    for variant in VARIANTS:
        files = sorted(OUT.glob(f"{variant}_seed*.parquet"))
        if not files:
            continue
        preds = [pd.read_parquet(f) for f in files]
        s = pd.DataFrame([{**evaluate._score(corpus, p, ref, tests),
                           "ticker_share": ticker_share(corpus, p)} for p in preds])
        rows.append({"model": variant, "seeds": len(s), **s.mean().to_dict(),
                     "mse_std": s["mse"].std(ddof=1) if len(s) > 1 else np.nan})
    cols = ["model", "seeds", "mse", "mse_std", "mse3", "mse7", "mse15", "mse30", "r2_oos",
            "rho_resid", "rho_within", "ticker_share", "n"]
    return pd.DataFrame(rows)[cols].round(4).to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--only", nargs="+", help="run just these test quarters")
    ap.add_argument("--smoke", action="store_true", help="write nothing")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    corpus = data.load_corpus("dec")
    tests = args.only or [t for t in corpus.splits if int(t[:4]) in YEARS]
    device = torch.device(args.device) if args.device else pick_device()
    x, pad = (t.to(device) for t in hier.pad_chunks(chunks.load_chunks(corpus)))
    prev = previous_call(corpus.frame)
    print(f"dec: {len(prev)} calls, {(prev < 0).sum()} without a previous call, "
          f"{len(tests)} test quarters, device {device}", flush=True)
    log = lambda s: print(s, flush=True)
    for seed in args.seeds:
        for variant in args.variants:
            path = OUT / f"{variant}_seed{seed}.parquet"
            if path.exists() and not args.smoke:
                print(f"== {variant} seed {seed}: already done", flush=True)
                continue
            t0 = time.time()
            print(f"== {variant} seed {seed}", flush=True)
            preds = run(corpus, x, pad, prev, tests, variant, seed, device, log)
            if not args.smoke:
                OUT.mkdir(parents=True, exist_ok=True)
                preds.to_parquet(path, index=False)
            print(f"  done in {time.time() - t0:.0f}s", flush=True)
    if not args.smoke:
        text = table(corpus, tests)
        print("\n" + text)
        (OUT / "table.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
