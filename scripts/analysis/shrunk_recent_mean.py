"""STPEV moved part of the way toward the firm's recent mean, label only.

  pred = STPEV + a * (recent - STPEV)

recent is the mean of the firm's last k earlier calls or an exponentially
weighted mean with half-life h calls. Everything uses only the calls of the
rolling split, as STPEV does. The candidate grid was fixed before looking at
test results:

  a in {0, 0.1, ..., 1.0}, k in {4, 8}, h in {2, 4, 8}
  selected:   (a, k or h) chosen per test quarter by MSE on the 4 preceding
              quarters, each predicted from its own earlier data (main row)
  default:    a = 0.5, h = 4, fixed in advance
  +sector:    selected shrunk mean plus w * last quarter's mean residual of the
              firm's sector, w in {0, 0.25, ..., 1}, chosen jointly (DEC only;
              STRUX has no sector field)
  grid rows:  every candidate on the test set, exploratory only

Run from the repo root (needs data/):
  PYTHONPATH=src python scripts/analysis/shrunk_recent_mean.py dec
  PYTHONPATH=src python scripts/analysis/shrunk_recent_mean.py strux
Writes results/analysis/shrunk_recent/<corpus>_{table,by_quarter,grid}.csv.
On DEC it also compares with M3 (reversal, lambda 0.3) and TF-IDF when their
predictions are on this machine.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

NAME = sys.argv[1] if len(sys.argv) > 1 else "dec"
YEARS = (2021, 2023) if NAME == "dec" else (2021, 2024)
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)
RECENT = [("last", 4), ("last", 8), ("ewm", 2), ("ewm", 4), ("ewm", 8)]
WS, VAL_Q = np.linspace(0, 1, 5), 4
OUT = RESULTS / "analysis" / "shrunk_recent"

corpus = data.load_corpus(NAME)
frame = corpus.frame
splits = sorted(corpus.splits, key=lambda t: (int(t[:4]), int(t[-1])))
tests = [t for t in splits if YEARS[0] <= int(t[:4]) <= YEARS[1]]
truth = frame.set_index("call_id")
has_sector = "sector" in frame.columns


def levels(test: str) -> dict:
    """STPEV and each recent mean for the calls of one test quarter (arrays, same row order)."""
    tr, va, te = corpus.masks(test)
    hist = frame[tr | va].sort_values("date")
    t = frame.loc[te]
    pev = hist[LABELS].mean()
    g = hist.groupby("ticker")

    def align(lvl: pd.DataFrame) -> np.ndarray:
        return lvl.reindex(t["ticker"]).fillna(pev).to_numpy()

    out = {"stpev": align(g[LABELS].mean())}
    age = g.cumcount(ascending=False)
    for how, n in RECENT:
        if how == "last":
            lvl = hist[age < n].groupby("ticker")[LABELS].mean()
        else:
            w = 0.5 ** (age / n)
            lvl = hist[LABELS].mul(w, axis=0).groupby(hist["ticker"]).sum().div(w.groupby(hist["ticker"]).sum(), axis=0)
        out[f"{how}-{n}"] = align(lvl)
    out["call_id"] = t["call_id"].to_numpy()
    out["y"] = t[LABELS].to_numpy()
    out["sector"] = t["sector"].to_numpy() if has_sector else None
    return out


L = {t: levels(t) for t in splits}


def sector_shift(test: str) -> np.ndarray:
    i = splits.index(test)
    if i == 0 or not has_sector:
        return np.zeros_like(L[test]["stpev"])
    p = L[splits[i - 1]]
    res = pd.DataFrame(p["y"] - p["stpev"]).groupby(p["sector"]).mean()
    return res.reindex(L[test]["sector"]).fillna(0).to_numpy()


SHIFT = {t: sector_shift(t) for t in splits}


def predict(test: str, rec: str, a: float, w: float = 0.0) -> np.ndarray:
    q = L[test]
    return q["stpev"] + a * (q[rec] - q["stpev"]) + w * SHIFT[test]


def mse(test: str, pred: np.ndarray) -> float:
    return float(((pred - L[test]["y"]) ** 2).mean())


def choose(test: str, options: list[tuple]) -> tuple:
    i = splits.index(test)
    val = splits[max(1, i - VAL_Q):i]  # the first split has no earlier quarter for the sector shift
    return min(options, key=lambda o: np.mean([mse(q, predict(q, *o)) for q in val]))


def frame_of(preds: dict) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(p, columns=LABELS).assign(call_id=L[t]["call_id"], test=t)
                      for t, p in preds.items()], ignore_index=True)


shrink_opts = [(f"{how}-{n}", a) for how, n in RECENT for a in ALPHAS]
picks = {"selected": {t: choose(t, shrink_opts) for t in tests}}
models = {"STPEV": frame_of({t: L[t]["stpev"] for t in tests}),
          "selected": frame_of({t: predict(t, *picks["selected"][t]) for t in tests}),
          "default a=0.5 ewm-4": frame_of({t: predict(t, "ewm-4", 0.5) for t in tests})}
if has_sector:
    opts = [(r, a, w) for r, a in shrink_opts for w in WS]
    picks["selected+sector"] = {t: choose(t, opts) for t in tests}
    models["selected+sector"] = frame_of({t: predict(t, *picks["selected+sector"][t]) for t in tests})
    sec_opts = [("stpev", 0.0, w) for w in WS]
    picks["stpev+sector"] = {t: choose(t, sec_opts) for t in tests}
    models["stpev+sector"] = frame_of({t: predict(t, *picks["stpev+sector"][t]) for t in tests})

if NAME == "dec":
    for name, folder, root in (("M3 rev 0.3", "hier_frozen_deberta_m1_m3_l0.3", RESULTS / "m3_tianzhi" / "unz" / "results"),
                               ("TF-IDF", "tfidf_ridge", RESULTS)):
        files = sorted((root / "preds" / "dec" / folder).glob("seed*.parquet"))
        if files:
            # one frame per seed: metrics and errors are averaged over seeds, as in the report
            models[name] = [p[p["test"].isin(tests)] for p in map(pd.read_parquet, files)]

ref = historical.stpev(corpus)
assert np.allclose(models["STPEV"].set_index("call_id")[LABELS],
                   ref.set_index("call_id").loc[models["STPEV"]["call_id"], LABELS])


def score(models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, err = [], {}
    for name, ps in models.items():
        ps = ps if isinstance(ps, list) else [ps]
        rows.append({"model": name, "seeds": len(ps),
                     **pd.DataFrame([evaluate._score(corpus, p, ref, tests) for p in ps]).mean().to_dict()})
        e = [((q[LABELS] - truth.loc[q.index, LABELS]) ** 2).mean(axis=1) for q in (p.set_index("call_id") for p in ps)]
        err[name] = pd.concat(e, axis=1).mean(axis=1)
    err = pd.DataFrame(err)
    by_q = err.groupby(ref.set_index("call_id").loc[err.index, "test"]).mean()
    by_t = err.groupby(truth.loc[err.index, "ticker"]).mean()
    draws = np.random.default_rng(0).integers(0, len(by_t), (10000, len(by_t)))
    extra = []
    for name in models:
        d = (by_t[name] - by_t["STPEV"]).to_numpy()
        lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
        extra.append({"diff_vs_stpev": d.mean(), "lo": lo, "hi": hi,
                      "q_won": f"{int((by_q[name] < by_q['STPEV']).sum())}/{len(by_q)}"})
    table = pd.concat([pd.DataFrame(rows), pd.DataFrame(extra)], axis=1).drop(columns=["rho_resid"])
    pairs = []
    for a in ("M3 rev 0.3", "TF-IDF"):
        for b in ("selected", "selected+sector"):
            if a in by_t and b in by_t:
                d = (by_t[b] - by_t[a]).to_numpy()
                lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
                pairs.append(f"{b} - {a}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return table, by_q, pairs


table, by_q, pairs = score(models)
grid = score({"STPEV": models["STPEV"],
              **{f"{r} a={a}": frame_of({t: predict(t, r, a) for t in tests}) for r, a in shrink_opts if a > 0}})[0]
OUT.mkdir(parents=True, exist_ok=True)
table.round(4).to_csv(OUT / f"{NAME}_table.csv", index=False)
by_q.round(4).to_csv(OUT / f"{NAME}_by_quarter.csv")
grid.round(4).to_csv(OUT / f"{NAME}_grid.csv", index=False)
pd.set_option("display.width", 220)
print(f"{NAME}: {len(tests)} test quarters, {table['n'].iloc[0]} calls, {frame.loc[frame['call_id'].isin(models['STPEV']['call_id']), 'ticker'].nunique()} firms")
print(table.round(4).to_string(index=False))
print("\n".join(pairs))
for k, v in picks.items():
    print(k, {t: tuple(str(x) for x in o) for t, o in v.items()})
print("\nEXPLORATORY grid, best 8 by test MSE:")
print(grid.sort_values("mse").head(8)[["model", "mse", "r2_oos", "lo", "hi", "q_won"]].round(4).to_string(index=False))
print(by_q.round(4).to_string())
