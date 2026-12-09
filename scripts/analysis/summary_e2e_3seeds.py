"""3-seed e2e summary vs STPEV / Random(Ticker) / frozen DeBERTa, using the repo's evaluate._score.

Run from the repo root with its venv:  .venv/bin/python summary3.py
All models are scored on the calls and test quarters the e2e seeds predicted.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

corpus = data.load_corpus("dec")
ref = historical.stpev(corpus)
truth = corpus.frame.set_index("call_id")

e2e_root = RESULTS / "preds_partial" / "dec" / "hier_e2e_deberta"
e2e = {}
for d in sorted(e2e_root.glob("seed*")):
    fs = sorted(d.glob("*.parquet"))
    if fs:
        e2e[d.name] = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
for k, v in e2e.items():
    print(f"e2e {k}: {v['test'].nunique()} quarters, {len(v)} calls")

common_q = sorted(set.intersection(*[set(v["test"]) for v in e2e.values()]))
calls = set.intersection(*[set(v.loc[v["test"].isin(common_q), "call_id"]) for v in e2e.values()])
print(f"scored on {len(common_q)} quarters ({common_q[0]}..{common_q[-1]}), {len(calls)} calls\n")


def restrict(p):
    return p[p["call_id"].isin(calls) & p["test"].isin(common_q)].drop_duplicates("call_id")


def share(v, t):
    m = v.groupby(t).transform("mean")
    return ((m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()


def ticker_r2(p):
    p = p.set_index("call_id")
    t = truth.loc[p.index, "ticker"]
    return np.mean([share(p[c], t) for c in LABELS])


def per_quarter(p):
    p = p.set_index("call_id")
    se = ((p[LABELS] - truth.loc[p.index, LABELS]) ** 2).mean(axis=1)
    return se.groupby(p["test"]).mean()


models = {
    "e2e fine-tuned DeBERTa": list(e2e.values()),
    "STPEV": [ref],
    "Random(Ticker)+MLP": [pd.read_parquet(f) for f in sorted((RESULTS / "preds/dec/random_ticker").glob("seed*.parquet"))],
    "Frozen DeBERTa": [pd.read_parquet(f) for f in sorted((RESULTS / "preds/dec/hier_frozen_deberta").glob("seed*.parquet"))],
}

rows, byq = [], {}
for name, preds in models.items():
    preds = [restrict(p) for p in preds]
    sc = pd.DataFrame([evaluate._score(corpus, p, ref, common_q) for p in preds])
    r2 = [ticker_r2(p) for p in preds]
    byq[name] = pd.concat([per_quarter(p) for p in preds], axis=1).mean(axis=1)
    rows.append({"model": name, "seeds": len(preds), "mse": sc["mse"].mean(),
                 "mse_std": sc["mse"].std(ddof=0), "per_seed_mse": " ".join(f"{x:.3f}" for x in sc["mse"]),
                 "r2_oos": sc["r2_oos"].mean(), "rho_within": sc["rho_within"].mean(),
                 "ticker_R2": np.mean(r2), "n": int(sc["n"].iloc[0])})

pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
idx = restrict(ref).set_index("call_id").index
t = truth.loc[idx, "ticker"]
print(f"true labels ticker R2: {np.mean([share(truth.loc[idx, c], t) for c in LABELS]):.3f}")
q = pd.DataFrame(byq)
print("\nPer-quarter MSE (seed means):")
print(q.round(3).to_string())
e = q["e2e fine-tuned DeBERTa"]
print(f"\ne2e (3-seed mean) beats STPEV in {(e < q['STPEV']).sum()} of {len(q)} quarters; "
      f"beats frozen in {(e < q['Frozen DeBERTa']).sum()} of {len(q)}; "
      f"beats Random(Ticker) in {(e < q['Random(Ticker)+MLP']).sum()} of {len(q)}")
