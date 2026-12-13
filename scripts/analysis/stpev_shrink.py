"""STPEV shrunk toward PEV: a text-free control for the TF-IDF follow-up.

pred = PEV + w * (STPEV - PEV), DEC test quarters 2021-2023. w = 1 is STPEV and
w = 0 is PEV. The grid is scored on the test quarters, so the best w is a
diagnostic of how much a plain shrinkage can gain, not a tuned model.

  .venv/bin/python scripts/analysis/stpev_shrink.py
"""
from __future__ import annotations

import pandas as pd

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS

YEARS = (2021, 2022, 2023)
WEIGHTS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0)


def main() -> None:
    corpus = data.load_corpus("dec")
    tests = [t for t in corpus.splits if int(t[:4]) in YEARS]
    stpev, pev = historical.stpev(corpus), historical.pev(corpus)
    assert (stpev["call_id"] == pev["call_id"]).all()
    rows = []
    for w in WEIGHTS:
        pred = stpev.copy()
        pred[LABELS] = pev[LABELS] + w * (stpev[LABELS] - pev[LABELS])
        s = evaluate._score(corpus, pred, stpev, tests)
        rows.append({"w": w, "mse": s["mse"], "r2_oos": s["r2_oos"], "rho_within": s["rho_within"]})
    print(pd.DataFrame(rows).round(4).to_markdown(index=False))


if __name__ == "__main__":
    main()
