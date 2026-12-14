"""Identity diagnostics shared by the standard model, M1 and M3.

identity_split: the protocol agreed for the post-hoc probe. Per ticker, by date,
  calls 1-12 train the model, 13-15 early-stop it, and 16 onward (16-20 on DEC)
  are never seen. A fresh probe is then fit on the call vectors of calls 1-15
  and tested on the held-out calls. The probe's training vectors come from calls
  the model has seen and its test vectors from calls it has not, which lowers
  accuracy for every model alike; say so when reporting.

probe: standardize + PCA (fit on probe-train) and three classifiers of
  increasing capacity, as in scripts/analysis/probe.py plus a 2-layer MLP. A
  drop that only appears for the linear probe means identity is hidden, not
  removed (Elazar and Goldberg 2018).

ticker_share: fraction of the variance of a model's predictions explained by
  the ticker (between-ticker sum of squares over total), averaged over horizons.
  The true labels sit at 0.36 on DEC 2021-2023; a company lookup table near 1.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .data import LABELS, Corpus

PROBES = {
    "lin": lambda: LogisticRegression(max_iter=3000, C=1.0),
    "mlp": lambda: MLPClassifier((512,), max_iter=500, alpha=1e-3, random_state=0),
    "mlp2": lambda: MLPClassifier((512, 512), max_iter=500, alpha=1e-3, random_state=0),
}


def identity_split(corpus: Corpus, n_train: int = 12, n_val: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(train, val, held-out) masks by each ticker's date order."""
    f = corpus.frame
    rank = f.groupby("ticker")["date"].rank(method="first").to_numpy()
    tr = rank <= n_train
    va = (rank > n_train) & (rank <= n_train + n_val)
    return tr, va, ~(tr | va)


def between_share(x: np.ndarray, groups: np.ndarray) -> float:
    xc = x - x.mean(0)
    means = pd.DataFrame(x).groupby(groups).transform("mean").to_numpy() - x.mean(0)
    return float((means ** 2).sum() / (xc ** 2).sum())


def _topk(p: np.ndarray, y: np.ndarray, k: int) -> float:
    return float(np.mean([t in np.argsort(-row)[:k] for row, t in zip(p, y)]))


def probe(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
          probes: tuple[str, ...] = tuple(PROBES)) -> dict:
    """Fresh ticker probes fit on x[train], scored on x[test]."""
    sc = StandardScaler().fit(x[train])
    xtr, xte = sc.transform(x[train]), sc.transform(x[test])
    pca = PCA(min(256, xtr.shape[0], xtr.shape[1]), random_state=0).fit(xtr)
    ptr, pte = pca.transform(xtr), pca.transform(xte)
    out = {"between_share": between_share(x, y), "chance": 1 / len(np.unique(y[train]))}
    for name in probes:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = PROBES[name]().fit(ptr, y[train])
        # predict_proba columns follow clf.classes_; map back to ticker ids
        p = np.zeros((len(pte), int(y.max()) + 1))
        p[:, clf.classes_] = clf.predict_proba(pte)
        out[f"{name}_top1"] = float((p.argmax(1) == y[test]).mean())
        out[f"{name}_top5"] = _topk(p, y[test], 5)
    return out


def ticker_share(corpus: Corpus, preds: pd.DataFrame, tests: list[str] | None = None) -> float:
    p = preds if tests is None else preds[preds["test"].isin(tests)]
    tick = corpus.frame.set_index("call_id").loc[p["call_id"], "ticker"].to_numpy()
    return float(np.mean([between_share(p[[c]].to_numpy(), tick) for c in LABELS]))


def residual_ticker_share(corpus: Corpus, preds: pd.DataFrame, stpev: pd.DataFrame,
                          tests: list[str] | None = None) -> float:
    """Ticker share of the learned correction after subtracting each call's STPEV."""
    keys = ["call_id", "test"]
    p = preds if tests is None else preds[preds["test"].isin(tests)]
    p = p.set_index(keys)[LABELS]
    ref = stpev.set_index(keys)[LABELS]
    if not p.index.is_unique or not ref.index.is_unique:
        raise ValueError("Duplicate call_id/test pairs in predictions or STPEV")
    return ticker_share(corpus, (p - ref.loc[p.index]).reset_index())
