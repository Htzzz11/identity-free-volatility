"""End-to-end M2 and its control on the four test quarters they were run on.

Scores STPEV, the end-to-end model, end-to-end M1, M2 (difference) and M2c
(concatenation) on the same four quarters, from saved predictions.
Needs data/ and results/ on this machine (neither is in git).
Run from the repo root:  uv run python report/numbers/make_numbers_m2.py
Writes dec_e2e_m2_4q.csv and dec_e2e_m2_4q_by_quarter.csv, and prints 95%
intervals from resampling the 90 tickers.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

HERE = Path(__file__).resolve().parent
TESTS = ["2021Q3", "2022Q2", "2023Q1", "2023Q4"]
MODELS = {"e2e": "hier_e2e_deberta", "e2e_m1": "hier_e2e_deberta_m1",
          "e2e_m2": "hier_e2e_deberta_m2", "e2e_m2c": "hier_e2e_deberta_m2c"}
SEEDS = (2021, 2022, 2023)
PAIRS = [("e2e_m2", "e2e_m2c"), ("e2e_m2", "e2e_m1"), ("e2e_m2c", "e2e_m1"),
         ("e2e_m2", "stpev"), ("e2e_m2c", "stpev"), ("e2e_m1", "stpev")]

corpus = data.load_corpus("dec")
ref = historical.stpev(corpus)
truth = corpus.frame.set_index("call_id")


def load(folder: str) -> list[pd.DataFrame]:
    root = RESULTS / "preds_partial" / "dec" / folder
    out = []
    for s in SEEDS:
        p = pd.concat([pd.read_parquet(root / f"seed{s}" / f"{t}.parquet") for t in TESTS])
        out.append(p)
    return out


preds = {"stpev": [ref[ref["test"].isin(TESTS)]]}
preds.update({name: load(folder) for name, folder in MODELS.items()})

rows, err, per_seed = [], {}, {}
for name, ps in preds.items():
    s = pd.DataFrame([evaluate._score(corpus, p, ref, TESTS) for p in ps])
    per_seed[name] = s["mse"].round(4).tolist()
    row = {"model": name, "seeds": len(ps), **s.drop(columns="rho_within").mean().to_dict(),
           "mse_std": s["mse"].std(ddof=0)}
    if "best_epoch" in ps[0]:
        kept = [p.groupby("test")["best_epoch"].first() for p in ps]
        row["epoch0_kept"] = int(sum((k == 0).sum() for k in kept))
    rows.append(row)
    ps = [p.set_index("call_id") for p in ps]
    err[name] = pd.concat([((p[LABELS] - truth.loc[p.index, LABELS]) ** 2).mean(axis=1) for p in ps],
                          axis=1).mean(axis=1)

table = pd.DataFrame(rows).round(4)
table.to_csv(HERE / "dec_e2e_m2_4q.csv", index=False)
print(table.to_string(index=False))
print("mse per seed:", per_seed)

err = pd.DataFrame(err)
quarter = ref.set_index("call_id").loc[err.index, "test"]
by_q = err.groupby(quarter).mean()
by_q.round(4).to_csv(HERE / "dec_e2e_m2_4q_by_quarter.csv")
print(by_q.round(4).to_string())

by_t = err.groupby(truth.loc[err.index, "ticker"]).mean()
draws = np.random.default_rng(0).integers(0, len(by_t), (10000, len(by_t)))
for a, b in PAIRS:
    d = (by_t[a] - by_t[b]).to_numpy()
    lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
    print(f"{a} - {b}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
          f"wins {(by_q[a] < by_q[b]).sum()} of {len(by_q)} quarters")

# Same comparison without 2022Q2, the quarter that carries most of the gap.
rest = by_q.drop(index="2022Q2").mean()
print("mean of the other three quarters:", rest.round(4).to_dict())
