"""Label-only baselines that could beat STPEV on DEC, 2021 to 2023.

STPEV predicts each firm's mean log volatility over every earlier call. If a
firm's level drifts, a mean over recent calls, or STPEV plus last quarter's
market-wide shift, might do better without reading any text. Every predictor
for a test quarter uses only the calls of its rolling split (all earlier
quarters), the same information STPEV uses.

  last-k       mean of the firm's last k earlier calls (k in 1, 2, 4, 8)
  ewm-h        exponentially weighted mean, half-life h calls (h in 1, 2, 4, 8)
  recent-sel   k or h (or plain STPEV) picked per test quarter by MSE on the
               4 preceding quarters, each predicted from its own earlier data
  +mkt / +sec  previous quarter's mean residual (all firms / same sector),
               times a weight in 0..1 picked the same way
  ORACLE       STPEV + this quarter's mean residual of the other firms; uses
               future labels, an upper bound on what a market shift can give

Run from the repo root (needs data/):
  PYTHONPATH=src python scripts/analysis/recent_mean_baseline.py
Writes results/analysis/recent_mean/{table.csv,by_quarter.csv}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

OUT = RESULTS / "analysis" / "recent_mean"
KS, HS, WS, VAL_Q = (1, 2, 4, 8), (1, 2, 4, 8), np.linspace(0, 1, 5), 4

corpus = data.load_corpus("dec")
frame = corpus.frame
splits = sorted(corpus.splits, key=lambda t: (int(t[:4]), int(t[-1])))
tests = [t for t in splits if 2021 <= int(t[:4]) <= 2023]
truth = frame.set_index("call_id")


def firm_level(test: str, how: str, n: int | None) -> pd.DataFrame:
    """Per-call prediction for the test quarter from the firm's earlier calls."""
    tr, va, te = corpus.masks(test)
    hist = frame[tr | va].sort_values("date")
    pev = hist[LABELS].mean()
    if how == "all":
        lvl = hist.groupby("ticker")[LABELS].mean()
    elif how == "last":
        lvl = hist.groupby("ticker").tail(n).groupby("ticker")[LABELS].mean()
    else:  # ewm, newest call weight 1, halves every n calls
        age = hist.groupby("ticker").cumcount(ascending=False)
        w = 0.5 ** (age / n)
        lvl = hist[LABELS].mul(w, axis=0).groupby(hist["ticker"]).sum().div(w.groupby(hist["ticker"]).sum(), axis=0)
    t = frame.loc[te]
    p = lvl.reindex(t["ticker"]).set_index(t.index).fillna(pev)
    return p.assign(call_id=t["call_id"].to_numpy(), test=test)


CANDS = {"stpev": ("all", None), **{f"last-{k}": ("last", k) for k in KS},
         **{f"ewm-{h}": ("ewm", h) for h in HS}}
pred = {name: {t: firm_level(t, *a) for t in splits} for name, a in CANDS.items()}


def qmse(p: pd.DataFrame) -> float:
    y = truth.loc[p["call_id"], LABELS].to_numpy()
    return float(((p[LABELS].to_numpy() - y) ** 2).mean())


def shift(base: dict, test: str, by: str | None) -> pd.Series | float:
    """Mean residual of the previous quarter's calls under the same base model."""
    i = splits.index(test)
    if i == 0:
        return 0.0
    prev = base[splits[i - 1]]
    res = truth.loc[prev["call_id"], LABELS].to_numpy() - prev[LABELS].to_numpy()
    res = pd.DataFrame(res, columns=LABELS, index=prev["call_id"])
    if by is None:
        return res.mean()
    return res.groupby(truth.loc[res.index, by].to_numpy()).mean()


def add_shift(base: dict, test: str, by: str | None, w: float) -> pd.DataFrame:
    p = base[test].copy()
    s = shift(base, test, by)
    if by is None:
        p[LABELS] = p[LABELS] + w * s.to_numpy()
    else:
        g = truth.loc[p["call_id"], by].to_numpy()
        p[LABELS] = p[LABELS].to_numpy() + w * s.reindex(g).fillna(0).to_numpy()
    return p


def select(test: str, options: dict) -> str:
    """Option with the lowest mean MSE on the VAL_Q quarters before the test quarter."""
    i = splits.index(test)
    prev = splits[max(0, i - VAL_Q):i]
    return min(options, key=lambda o: np.mean([qmse(options[o](q)) for q in prev]))


def selected(options: dict) -> tuple[pd.DataFrame, list[str]]:
    picks = [select(t, options) for t in tests]
    return pd.concat([options[o](t) for o, t in zip(picks, tests)], ignore_index=True), picks


models, picks = {}, {}
for name in CANDS:
    models[name] = pd.concat([pred[name][t] for t in tests], ignore_index=True)
recent_opts = {n: (lambda t, n=n: pred[n][t]) for n in CANDS}
models["recent-sel"], picks["recent-sel"] = selected(recent_opts)
sel_by_q = {t: recent_opts[select(t, recent_opts)](t) for t in splits[1:]}
for by, tag in ((None, "mkt"), ("sector", "sec")):
    opts = {w: (lambda t, w=w, by=by: add_shift(pred["stpev"], t, by, w)) for w in WS}
    models[f"stpev+{tag}"], picks[f"stpev+{tag}"] = selected(opts)
# Combined: the selected recent mean plus the previous quarter's shift of its own residuals.
opts = {w: (lambda t, w=w: add_shift({**sel_by_q, splits[0]: pred["stpev"][splits[0]]}, t, None, w)) for w in WS}
models["recent-sel+mkt"], picks["recent-sel+mkt"] = selected(opts)

# ORACLE: same-quarter mean residual of the other firms (leave one out).
o = models["stpev"].copy()
res = truth.loc[o["call_id"], LABELS].to_numpy() - o[LABELS].to_numpy()
res = pd.DataFrame(res, columns=LABELS)
g = o["test"].to_numpy()
tot, cnt = res.groupby(g).transform("sum"), res.groupby(g).transform("count")
o[LABELS] = o[LABELS].to_numpy() + ((tot - res) / (cnt - 1)).to_numpy()
models["ORACLE stpev+same-q mkt"] = o

ref = historical.stpev(corpus)
assert np.allclose(models["stpev"].set_index("call_id")[LABELS],
                   ref.set_index("call_id").loc[models["stpev"]["call_id"], LABELS])
rows, err = [], {}
for name, p in models.items():
    rows.append({"model": name, **evaluate._score(corpus, p, ref, tests)})
    q = p.set_index("call_id")
    err[name] = ((q[LABELS] - truth.loc[q.index, LABELS]) ** 2).mean(axis=1)
table = pd.DataFrame(rows).drop(columns=["rho_resid", "n"])
err = pd.DataFrame(err)
quarter = ref.set_index("call_id").loc[err.index, "test"]
by_q = err.groupby(quarter).mean()
by_t = err.groupby(truth.loc[err.index, "ticker"]).mean()
draws = np.random.default_rng(0).integers(0, len(by_t), (10000, len(by_t)))
ci = []
for name in models:
    d = (by_t[name] - by_t["stpev"]).to_numpy()
    lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
    ci.append({"diff_vs_stpev": d.mean(), "lo": lo, "hi": hi,
               "q_won": int((by_q[name] < by_q["stpev"]).sum())})
table = pd.concat([table, pd.DataFrame(ci)], axis=1)
OUT.mkdir(parents=True, exist_ok=True)
table.round(4).to_csv(OUT / "table.csv", index=False)
by_q.round(4).to_csv(OUT / "by_quarter.csv")
pd.set_option("display.width", 200)
print(table.round(4).to_string(index=False))
for k, v in picks.items():
    print(k, "picks:", dict(zip(tests, map(str, v))))
print(by_q[["stpev", "recent-sel", "stpev+mkt", "recent-sel+mkt", "ORACLE stpev+same-q mkt"]].round(4).to_string())
