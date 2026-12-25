"""Where does TF-IDF's gain over STPEV come from?

TF-IDF + ridge on the raw target is the only text model that clearly beats
STPEV. Its implied correction c = prediction - STPEV could carry firm drift
(what the shrunk recent mean already captures), firm identity words, or
call-specific signal. On the report's test set:

  1) split c into its per-firm mean over the test calls and the rest, next to
     the true residual and the shrunk recent mean (shrunk_recent_mean.py)
  2) MSE of STPEV + c, + within part only, + firm part only (the firm part is
     a mean over the test period: a diagnostic, not a forecast)
  3) correlations with firm drift (half-life 4 mean minus STPEV), the firm's
     true test-period residual, and the shrunk recent-mean correction
  4) residual ridge: the same TF-IDF features fit to v - base, with base =
     STPEV or the selected shrunk recent mean of that test quarter, applied
     to every row the way M1 uses STPEV; alpha from val, refit on train + val
  5) DEC only: the 30 largest weights of the raw and the shrunk-residual
     ridge in three quarters, tagged by how many firms use the term

Run from the repo root (needs data/ and the TF-IDF predictions in results/):
  PYTHONPATH=src python scripts/analysis/tfidf_decomposition.py dec
  PYTHONPATH=src python scripts/analysis/tfidf_decomposition.py strux
Writes results/analysis/tfidf_decomposition/<corpus>_*.csv.
"""
from __future__ import annotations

import contextlib
import io
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge

from identity_free_volatility import data, evaluate
from identity_free_volatility.baselines import historical, tfidf
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

NAME = sys.argv[1] if len(sys.argv) > 1 else "dec"
OUT = RESULTS / "analysis" / "tfidf_decomposition"
ALPHAS = tfidf.ALPHAS + (30.0, 100.0)
TOP_QUARTERS = ("2021Q1", "2022Q2", "2023Q4")

# The shrunk recent mean, selected exactly as in shrunk_recent_mean.py.
sys.argv = [sys.argv[0], NAME]
with contextlib.redirect_stdout(io.StringIO()):
    sh = runpy.run_path(str(Path(__file__).with_name("shrunk_recent_mean.py")))
corpus, tests, L, picks = sh["corpus"], sh["tests"], sh["L"], sh["picks"]["selected"]
frame = corpus.frame
truth = frame.set_index("call_id")
ref = historical.stpev(corpus).set_index("call_id")
ref = ref[ref["test"].isin(tests)]
ids = ref.index
tick = truth.loc[ids, "ticker"].to_numpy()
y = truth.loc[ids, LABELS].to_numpy()
base = ref[LABELS].to_numpy()
true_res = y - base


def aligned(p: pd.DataFrame) -> np.ndarray:
    return p.set_index("call_id").loc[ids, LABELS].to_numpy()


shrunk = aligned(sh["models"]["selected"])
drift = aligned(pd.concat([pd.DataFrame(L[t]["ewm-4"], columns=LABELS).assign(call_id=L[t]["call_id"])
                           for t in tests])) - base
preds = {"STPEV": base, "shrunk recent (selected)": shrunk,
         "TF-IDF raw": aligned(pd.read_parquet(RESULTS / "preds" / NAME / "tfidf_ridge" / "seed0.parquet"))}
m3 = RESULTS / "m3_tianzhi" / "unz" / "results" / "preds" / "dec" / "hier_frozen_deberta_m1_m3_l0.3"
m3_seeds = [aligned(pd.read_parquet(f)) for f in sorted(m3.glob("seed*.parquet"))] if NAME == "dec" else []


# 4) residual ridge on the same features
def base_rows(test: str, kind: str) -> np.ndarray:
    """STPEV or the selected shrunk mean of this test quarter, for every row of the corpus."""
    tr, va, _ = corpus.masks(test)
    hist = frame[tr | va].sort_values("date")
    pev = hist[LABELS].mean()
    g = hist.groupby("ticker")
    st = g[LABELS].mean()
    out = st
    if kind == "shrunk":
        rec, a = picks[test]
        how, n = rec.split("-")
        age = g.cumcount(ascending=False)
        if how == "last":
            lvl = hist[age < int(n)].groupby("ticker")[LABELS].mean()
        else:
            w = 0.5 ** (age / float(n))
            lvl = hist[LABELS].mul(w, axis=0).groupby(hist["ticker"]).sum().div(w.groupby(hist["ticker"]).sum(), axis=0)
        out = st + float(a) * (lvl - st)
    return out.reindex(frame["ticker"]).fillna(pev).to_numpy(dtype=float)


texts = data.load_text(corpus)
cv = CountVectorizer(lowercase=True, ngram_range=(1, 2), min_df=tfidf.MIN_DF,
                     token_pattern=tfidf.TOKEN, dtype=np.float32)
counts = cv.fit_transform(texts).tocsr()
vocab = np.asarray(cv.get_feature_names_out())
codes = pd.factorize(frame["ticker"])[0]
del texts


def features(fit_rows: np.ndarray, rows: list[np.ndarray]):
    sub = counts[fit_rows]
    df = np.asarray((sub > 0).sum(axis=0)).ravel()
    tf = np.asarray(sub.sum(axis=0)).ravel()
    keep = np.flatnonzero(df >= tfidf.MIN_DF)
    if len(keep) > tfidf.MAX_FEATURES:
        keep = np.sort(keep[np.argsort(-tf[keep], kind="stable")[:tfidf.MAX_FEATURES]])
    t = TfidfTransformer(sublinear_tf=True).fit(sub[:, keep])
    return [t.transform(counts[r][:, keep]) for r in rows], keep


def n_firms(fit_rows: np.ndarray, keep: np.ndarray) -> np.ndarray:
    c = codes[fit_rows]
    group = sparse.csr_matrix((np.ones(len(c), dtype=np.float32), (c, np.arange(len(c)))))
    return np.asarray(((group @ (counts[fit_rows][:, keep] > 0).astype(np.float32)) > 0).sum(axis=0)).ravel()


def ridge(test: str, kind: str, top: bool = False):
    tr, va, te = corpus.masks(test)
    b = np.zeros((len(frame), len(LABELS))) if kind == "raw" else base_rows(test, kind)
    z = corpus.y - b
    (x_tr, x_va), _ = features(tr, [tr, va])
    alphas = tfidf.ALPHAS if kind == "raw" else ALPHAS
    val = {a: float(((Ridge(alpha=a).fit(x_tr, z[tr]).predict(x_va) - z[va]) ** 2).mean()) for a in alphas}
    alpha = min(val, key=val.get)
    fit = tr | va
    (x_fit, x_te), keep = features(fit, [fit, te])
    model = Ridge(alpha=alpha).fit(x_fit, z[fit])
    pred = pd.DataFrame(model.predict(x_te) + b[te], columns=LABELS).assign(call_id=frame.loc[te, "call_id"].to_numpy())
    if not top:
        return pred, None
    w = np.abs(model.coef_).mean(0)
    sign = np.sign(model.coef_.mean(0))
    best = np.argsort(-w)[:30]
    firms = n_firms(fit, keep)
    terms = pd.DataFrame({"test": test, "model": kind, "term": vocab[keep[best]], "mean_abs_w": w[best],
                          "sign": sign[best].astype(int), "firms_using": firms[best],
                          "firm_specific": firms[best] < 10})
    return pred, terms


top_terms = []
for kind, label in (("stpev", "TF-IDF resid on STPEV"), ("shrunk", "TF-IDF resid on shrunk")):
    out = []
    for t in tests:
        p, terms = ridge(t, kind, top=(NAME == "dec" and kind == "shrunk" and t in TOP_QUARTERS))
        out.append(p)
        if terms is not None:
            top_terms.append(terms)
    preds[label] = aligned(pd.concat(out))
if NAME == "dec":
    for t in TOP_QUARTERS:
        top_terms.append(ridge(t, "raw", top=True)[1])


def firm_split(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = pd.DataFrame(c).groupby(tick).transform("mean").to_numpy()
    return m, c - m


def decomp(c: np.ndarray) -> dict:
    m, w = firm_split(c)
    between, within = ((m - c.mean(0)) ** 2).mean(0), (w ** 2).mean(0)
    return {"between_var": between.mean(), "within_var": within.mean(),
            "firm_share": (between / (between + within)).mean(), "mean_abs": np.abs(c).mean()}


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])]))


def firm_corr(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = pd.DataFrame(a).groupby(tick).mean(), pd.DataFrame(b).groupby(tick).mean()
    return float(np.mean([np.corrcoef(fa[j], fb[j])[0, 1] for j in fa]))


def within_corr(a: np.ndarray, b: np.ndarray) -> float:
    return corr(firm_split(a)[1], firm_split(b)[1])


quarter = ref["test"].to_numpy()


def qmse(p: np.ndarray) -> float:
    return float(pd.DataFrame((p - y) ** 2).groupby(quarter).mean().to_numpy().mean())


firms = np.unique(tick)
draws = np.random.default_rng(0).integers(0, len(firms), (10000, len(firms)))


def ci(ea: np.ndarray, eb: np.ndarray) -> str:
    d = pd.Series(ea - eb).groupby(tick).mean().loc[firms].to_numpy()
    lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
    return f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def err(p: np.ndarray) -> np.ndarray:
    return ((p - y) ** 2).mean(1)


e_st, e_sh = err(base), err(shrunk)
dec_rows = [{"model": "true residual", **decomp(true_res)}]
cor_rows, mse_rows = [], []
cands = {k: [v] for k, v in preds.items() if k != "STPEV"}
if m3_seeds:
    cands["M3 rev 0.3"] = m3_seeds
for name, ps in cands.items():
    cs = [p - base for p in ps]
    dec_rows.append({"model": name, **pd.DataFrame([decomp(c) for c in cs]).mean().to_dict()})
    cor_rows.append({"model": name,
                     "c~true resid": np.mean([corr(c, true_res) for c in cs]),
                     "within c~within true resid": np.mean([within_corr(c, true_res) for c in cs]),
                     "firm c~firm true resid": np.mean([firm_corr(c, true_res) for c in cs]),
                     "firm c~firm drift": np.mean([firm_corr(c, drift) for c in cs]),
                     "c~shrunk correction": np.mean([corr(c, shrunk - base) for c in cs])})
    parts = {"full": [base + c for c in cs], "within only": [base + firm_split(c)[1] for c in cs],
             "firm only": [base + firm_split(c)[0] for c in cs]}
    e = {k: np.mean([err(p) for p in v], axis=0) for k, v in parts.items()}
    q_won = int((pd.Series(e["full"]).groupby(quarter).mean() < pd.Series(e_st).groupby(quarter).mean()).sum())
    rho = np.mean([evaluate._score(corpus, pd.DataFrame(p, columns=LABELS).assign(call_id=ids, test=quarter),
                                   ref.reset_index(), tests)["rho_within"] for p in parts["full"]])
    mse_rows.append({"model": name, **{f"mse {k}": np.mean([qmse(p) for p in v]) for k, v in parts.items()},
                     "rho_w": rho, "q_won": f"{q_won}/{len(tests)}",
                     "full - stpev": ci(e["full"], e_st), "full - shrunk": ci(e["full"], e_sh),
                     "within - stpev": ci(e["within only"], e_st), "firm - stpev": ci(e["firm only"], e_st)})
mse_rows.insert(0, {"model": "STPEV", "mse full": qmse(base)})

OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 40)
print(f"{NAME}: {len(ids)} calls, {len(firms)} firms, {len(tests)} test quarters")
for fname, rows in (("decomposition", dec_rows), ("correlations", cor_rows), ("mse_ablation", mse_rows)):
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / f"{NAME}_{fname}.csv", index=False)
    print(f"\n== {fname}\n{t.round(4).to_string(index=False)}")
if top_terms:
    t = pd.concat(top_terms)
    t.round(5).to_csv(OUT / f"{NAME}_top_terms.csv", index=False)
    print("\n== share of the 30 largest weights on firm-specific terms (<10 firms)")
    print(t.groupby(["model", "test"])["firm_specific"].mean().round(2).to_string())
    for (m, q), g in t.groupby(["model", "test"]):
        print(f"\n{m} {q}: " + ", ".join(f"{r.term}{'*' if r.firm_specific else ''}({'+' if r.sign > 0 else '-'})"
                                         for r in g.itertuples()))
