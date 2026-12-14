"""Recompute every DEC number in Table 1 and the figure from saved predictions.

Needs data/ and results/ on this machine (neither is in git). Models without
predictions are skipped, so this also works before M1 and M3 are in.
Run from the repo root:  uv run python report/numbers/make_numbers.py
Writes dec_2021_2023.csv (one row per model) and dec_mse_by_quarter.csv, and
prints 95% intervals from resampling the 90 tickers.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

HERE = Path(__file__).resolve().parent
# name in the tables -> folder. "partial" folders hold one parquet per quarter (run_e2e.py).
MODELS = {m: ("preds", m) for m in [
    "pev", "stpev", "random_all", "random_ticker", "openai_mlp", "summary_sonnet-5-5_mlp",
    "summary_haiku-5-5_mlp", "tfidf_ridge", "hier_frozen_deberta"]}
MODELS["e2e"] = ("preds_partial", "hier_e2e_deberta")
MODELS["e2e_m1"] = ("preds_partial", "hier_e2e_deberta_m1")
MODELS["hier_frozen_deberta_m1"] = ("preds", "hier_frozen_deberta_m1")
# M3: add the chosen lambda, e.g. MODELS["m3"] = ("preds", "hier_frozen_deberta_m1_m3c_l1")
PAIRS = [("tfidf_ridge", "stpev"), ("e2e", "hier_frozen_deberta"), ("e2e", "stpev"),
         ("e2e", "random_ticker"), ("e2e_m1", "stpev"), ("e2e_m1", "e2e")]

corpus = data.load_corpus("dec")
ref = historical.stpev(corpus)
truth = corpus.frame.set_index("call_id")
tests = [t for t in corpus.splits if 2021 <= int(t[:4]) <= 2023]


def load(kind: str, folder: str) -> list[pd.DataFrame]:
    root = RESULTS / kind / "dec" / folder
    if kind == "preds":
        files = sorted(root.glob("seed*.parquet"))
        if not files and folder == "hier_frozen_deberta_m1":   # written by scripts/run_m2.py
            files = sorted((RESULTS / "analysis" / "m2_frozen").glob("single_seed*.parquet"))
        out = [pd.read_parquet(f) for f in files]
    else:
        out = [pd.concat([pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))])
               for d in sorted(root.glob("seed*")) if any(d.glob("*.parquet"))]
    out = [p[p["test"].isin(tests)] for p in out]
    full = [p for p in out if p["test"].nunique() == len(tests)]
    if len(full) < len(out):
        print(f"{folder}: {len(out) - len(full)} unfinished seed(s) left out")
    return full


def share(v: pd.Series, tick: pd.Series) -> float:
    m = v.groupby(tick).transform("mean")
    return ((m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()


rows, err = [], {}
for name, where in MODELS.items():
    preds = load(*where)
    if not preds:
        print(f"{name}: no predictions, skipped")
        continue
    s = pd.DataFrame([evaluate._score(corpus, p, ref, tests) for p in preds])
    preds = [p.set_index("call_id") for p in preds]
    r2 = [np.mean([share(p[c], truth.loc[p.index, "ticker"]) for c in LABELS]) for p in preds]
    rows.append({"model": name, "seeds": len(preds), **s.mean().to_dict(), "mse_std": s["mse"].std(ddof=0),
                 "tickerR2": np.mean(r2)})
    err[name] = pd.concat([((p[LABELS] - truth.loc[p.index, LABELS]) ** 2).mean(axis=1) for p in preds],
                          axis=1).mean(axis=1)

table = pd.DataFrame(rows).round(4)
table.to_csv(HERE / "dec_2021_2023.csv", index=False)
print(table.to_string(index=False))
err = pd.DataFrame(err)
quarter = ref.set_index("call_id").loc[err.index, "test"]
by_q = err.groupby(quarter).mean()
by_q.round(4).to_csv(HERE / "dec_mse_by_quarter.csv")
by_t = err.groupby(truth.loc[err.index, "ticker"]).mean()
draws = np.random.default_rng(0).integers(0, len(by_t), (10000, len(by_t)))
for a, b in PAIRS:
    if a in by_t and b in by_t:
        d = (by_t[a] - by_t[b]).to_numpy()
        lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
        print(f"{a} - {b}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], wins {(by_q[a] < by_q[b]).sum()} of {len(by_q)} quarters")

# M1 predictions contain STPEV, so their ticker share is high by construction.
# Share of the predicted residual alone, next to the same share of the true residual.
r = ref.set_index("call_id")
r = r[r["test"].isin(tests)]
true_res = truth.loc[r.index, LABELS] - r[LABELS]
print(f"true residual: ticker share {np.mean([share(true_res[c], truth.loc[r.index, 'ticker']) for c in LABELS]):.4f}")
for name in ("e2e_m1", "hier_frozen_deberta_m1"):
    out = []
    for p in load(*MODELS[name]):
        p = p.set_index("call_id")
        res = p[LABELS] - r.loc[p.index, LABELS]
        out.append(np.mean([share(res[c], truth.loc[p.index, "ticker"]) for c in LABELS]))
    if out:
        print(f"{name}: ticker share of the predicted residual {np.mean(out):.4f}, per seed {np.round(out, 4)}")
