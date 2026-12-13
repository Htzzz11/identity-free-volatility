"""STPEV shrunk toward PEV, with the weight chosen on validation (no text).

scripts/analysis/stpev_shrink.py scores its grid on the test quarters, so its best
weight is only a diagnostic. Here, for each test quarter: company and global means
come from the train calls, the weight w minimizes MSE on the validation calls, and
the final means use train + validation, as STPEV does.
Run from the repo root:  uv run python report/numbers/stpev_shrink_val.py
"""
import numpy as np
import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS

corpus = data.load_corpus("dec")
tests = [t for t in corpus.splits if 2021 <= int(t[:4]) <= 2023]
ref = historical.stpev(corpus)
y, frame = corpus.y, corpus.frame


def means(hist):
    h = frame[hist]
    glob = h[LABELS].mean().to_numpy(dtype=float)
    own = h.groupby("ticker")[LABELS].mean().reindex(frame["ticker"]).to_numpy(dtype=float)
    return glob, np.where(np.isnan(own), glob, own)


out, chosen = [], []
for test in tests:
    tr, va, te = corpus.masks(test)
    glob, own = means(tr)
    grid = np.arange(0, 1.0001, 0.05)
    w = min(grid, key=lambda w: ((glob + w * (own[va] - glob) - y[va]) ** 2).mean())
    glob, own = means(tr | va)
    chosen.append(round(float(w), 2))
    out.append(pd.DataFrame(glob + w * (own[te] - glob), columns=LABELS).assign(
        call_id=frame.loc[te, "call_id"].to_numpy(), test=test))
pred = pd.concat(out, ignore_index=True)
s = evaluate._score(corpus, pred, ref, tests)
print("weights per quarter:", chosen)
print({k: round(float(s[k]), 4) for k in ("mse", "mse3", "mse7", "mse15", "mse30", "r2_oos", "rho_within")})

# gap to TF-IDF, resampling tickers
truth = frame.set_index("call_id")
tf = pd.read_parquet(evaluate.RESULTS / "preds/dec/tfidf_ridge/seed0.parquet").set_index("call_id").loc[pred["call_id"]]
p = pred.set_index("call_id")
t = truth.loc[p.index, LABELS]
d = ((tf[LABELS] - t) ** 2).mean(axis=1) - ((p[LABELS] - t) ** 2).mean(axis=1)
by_t = d.groupby(truth.loc[p.index, "ticker"]).mean().to_numpy()
draws = np.random.default_rng(0).integers(0, len(by_t), (10000, len(by_t)))
lo, hi = np.percentile(by_t[draws].mean(1), [2.5, 97.5])
print(f"tfidf - shrunk STPEV: {by_t.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
