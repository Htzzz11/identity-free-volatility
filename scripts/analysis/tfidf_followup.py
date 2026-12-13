"""Does TF-IDF carry signal beyond the ticker mean?  DEC, test quarters 2021-2023.

Three questions, one grid:
  target raw / resid   resid = train ridge on v - STPEV and add STPEV back, the
                       same residual M1 uses (models.e2e.stpev_base)
  min_tickers k        keep only terms that occur in calls of at least k distinct
                       tickers among the fitting rows; k = 1 is the plain baseline,
                       large k removes product names, executive names and the like
For every cell: MSE (per quarter, then averaged), r2_oos against STPEV,
rho_resid, rho_within, and the share of prediction variance explained by ticker.
The alpha grid of baselines/tfidf.py is extended with 30 and 100, because the
residual target wants far more shrinkage than the raw one.

  .venv/bin/python scripts/analysis/tfidf_followup.py
Writes results/analysis/tfidf_followup/ (predictions and a markdown table).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import Ridge

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical, tfidf
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

YEARS = (2021, 2022, 2023)
MIN_TICKERS = (1, 10, 30, 60, 80)
OUT = RESULTS / "analysis" / "tfidf_followup"


def stpev_base(corpus, test):
    tr, va, _ = corpus.masks(test)
    hist = corpus.frame[tr | va]
    own = hist.groupby("ticker")[LABELS].mean().reindex(corpus.frame["ticker"]).to_numpy(dtype=float)
    return np.where(np.isnan(own), hist[LABELS].mean().to_numpy(dtype=float), own)


def features(counts, ticker_code, fit_rows, rows, min_tickers):
    sub = counts[fit_rows]
    present = (sub > 0).astype(np.float32)
    df = np.asarray(present.sum(axis=0)).ravel()
    tf = np.asarray(sub.sum(axis=0)).ravel()
    ok = df >= tfidf.MIN_DF
    if min_tickers > 1:
        codes = ticker_code[fit_rows]
        group = sparse.csr_matrix((np.ones(len(codes), dtype=np.float32),
                                   (codes, np.arange(len(codes)))))
        n_tickers = np.asarray(((group @ present) > 0).sum(axis=0)).ravel()
        ok &= n_tickers >= min_tickers
    keep = np.flatnonzero(ok)
    if len(keep) > tfidf.MAX_FEATURES:
        keep = np.sort(keep[np.argsort(-tf[keep], kind="stable")[:tfidf.MAX_FEATURES]])
    t = TfidfTransformer(sublinear_tf=True).fit(sub[:, keep])
    return [t.transform(counts[r][:, keep]) for r in rows], len(keep)


def run(corpus, counts, ticker_code, tests, target, min_tickers):
    y, out, sizes, alphas = corpus.y, [], [], []
    for test in tests:
        tr, va, te = corpus.masks(test)
        base = stpev_base(corpus, test) if target == "resid" else np.zeros_like(y)
        z = y - base
        (x_tr, x_va), _ = features(counts, ticker_code, tr, [tr, va], min_tickers)
        val = {}
        for a in tfidf.ALPHAS + (30.0, 100.0):
            m = Ridge(alpha=a).fit(x_tr, z[tr])
            val[a] = float(((m.predict(x_va) - z[va]) ** 2).mean())
        alpha = min(val, key=val.get)
        fit = tr | va
        (x_fit, x_te), n_feat = features(counts, ticker_code, fit, [fit, te], min_tickers)
        pred = Ridge(alpha=alpha).fit(x_fit, z[fit]).predict(x_te) + base[te]
        sizes.append(n_feat)
        alphas.append(alpha)
        out.append(pd.DataFrame(pred, columns=LABELS).assign(
            call_id=corpus.frame.loc[te, "call_id"].to_numpy(), test=test))
    return pd.concat(out, ignore_index=True), int(np.mean(sizes)), alphas


def ticker_share(corpus, preds):
    p = preds.set_index("call_id")
    t = corpus.frame.set_index("call_id").loc[p.index, "ticker"]

    def share(v):
        m = v.groupby(t).transform("mean")
        return ((m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()
    return float(np.mean([share(p[c]) for c in LABELS]))


def main():
    t0 = time.time()
    corpus = data.load_corpus("dec")
    tests = [t for t in corpus.splits if int(t[:4]) in YEARS]
    counts = tfidf.count_matrix(data.load_text(corpus))
    ticker_code = pd.factorize(corpus.frame["ticker"])[0]
    print(f"count matrix {counts.shape}, {corpus.frame.ticker.nunique()} tickers, "
          f"{len(tests)} test quarters, {time.time() - t0:.0f}s", flush=True)
    ref = historical.stpev(corpus)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"model": "stpev", "features": 0,
             **evaluate._score(corpus, ref, ref, tests),
             "ticker_share": ticker_share(corpus, ref[ref["test"].isin(tests)])}]
    for target in ("raw", "resid"):
        for k in MIN_TICKERS:
            t1 = time.time()
            preds, n_feat, alphas = run(corpus, counts, ticker_code, tests, target, k)
            name = f"tfidf_{target}_k{k}"
            preds.to_parquet(OUT / f"{name}.parquet", index=False)
            s = evaluate._score(corpus, preds, ref, tests)
            rows.append({"model": name, "features": n_feat, **s,
                         "ticker_share": ticker_share(corpus, preds)})
            print(f"{name}: mse {s['mse']:.4f} features {n_feat} alphas {alphas} "
                  f"{time.time() - t1:.0f}s", flush=True)
    cols = ["model", "features", "mse", "mse3", "mse7", "mse15", "mse30", "r2_oos",
            "rho_resid", "rho_within", "ticker_share", "n"]
    table = pd.DataFrame(rows)[cols]
    text = table.round(4).to_markdown(index=False)
    print("\n" + text)
    (OUT / "table.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
