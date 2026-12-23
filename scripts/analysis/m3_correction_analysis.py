"""Why does M3 make the predicted correction more firm-specific?

With adversarial training (M3) the share of the predicted correction
c = prediction - STPEV that the ticker explains rose from 8.3% (M1 control)
to 20.1% (reversal, lambda 0.3). This script asks where that comes from,
on the report's DEC test set (2021Q1 to 2023Q4, 1,080 calls):

  a) split c into its per-firm mean over the test calls (firm part) and the
     rest (within part); absolute variances and the firm share, next to the
     same split of the true residual y - STPEV
  b) correlations of c with label-only signals: last quarter's mean residual
     of the firm's sector (as in recent_mean_baseline.py), the firm's true
     mean residual over the test period, and recent minus long-run firm mean
     (half-life 4 calls minus STPEV)
  c) MSE of STPEV + c, STPEV + within part only, STPEV + firm part only. The
     firm part is a mean over the test period, so these are diagnostics,
     not forecasts
  d) probes for coarse attributes on the identity-split call vectors:
     sector, high or low firm volatility, and the sign of last quarter's
     sector residual, next to ticker accuracy. The vectors come from a
     separate encoder trained on calls 1-12 of each firm (see the README
     in the results zip), not from the rolling forecasters

Inputs: Tianzhi's results zip unpacked at results/m3_tianzhi/unz (preds,
vectors, call_map.csv) and local DEC labels. Only data files are read.
Run from the repo root:
  PYTHONPATH=src python scripts/analysis/m3_correction_analysis.py
Writes results/analysis/m3_correction/*.csv.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from identity_free_volatility import data
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

warnings.filterwarnings("ignore")
SRC = RESULTS / "m3_tianzhi" / "unz"
OUT = RESULTS / "analysis" / "m3_correction"
SEEDS = (2021, 2022, 2023)
LAMS = ("0.03", "0.1", "0.3", "1", "3")
MODELS = {"M1 control": "hier_frozen_deberta_m1",
          **{f"rev {l}": f"hier_frozen_deberta_m1_m3_l{l}" for l in LAMS},
          **{f"conf {l}": f"hier_frozen_deberta_m1_m3c_l{l}" for l in LAMS}}
rng = np.random.default_rng(0)

corpus = data.load_corpus("dec")
frame = corpus.frame
truth = frame.set_index("call_id")
splits = sorted(corpus.splits, key=lambda t: (int(t[:4]), int(t[-1])))
tests = [t for t in splits if 2021 <= int(t[:4]) <= 2023]
ref_all = historical.stpev(corpus).set_index("call_id")
ref = ref_all[ref_all["test"].isin(tests)]
ids = ref.index
tick = truth.loc[ids, "ticker"].to_numpy()
y = truth.loc[ids, LABELS].to_numpy()
base = ref[LABELS].to_numpy()
true_res = y - base


def firm_split(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = pd.DataFrame(c).groupby(tick).transform("mean").to_numpy()
    return m, c - m


def decomp(c: np.ndarray) -> dict:
    m, w = firm_split(c)
    between = ((m - c.mean(0)) ** 2).mean(0)
    within = (w ** 2).mean(0)
    return {"between_var": between.mean(), "within_var": within.mean(),
            "firm_share": (between / (between + within)).mean(),
            "mean_abs": np.abs(c).mean()}


# Label-only signals, aligned with ids.
sec_of = truth["sector"]
res_q = (truth.loc[ref_all.index, LABELS] - ref_all[LABELS]).assign(
    test=ref_all["test"], sector=sec_of.loc[ref_all.index].to_numpy())
sec_mean = res_q.groupby(["test", "sector"])[LABELS].mean()
prev = {t: splits[i - 1] for i, t in enumerate(splits) if i}


def sector_shift(call_ids, quarters) -> np.ndarray:
    keys = [(prev.get(q), sec_of[c]) for c, q in zip(call_ids, quarters)]
    return sec_mean.reindex(keys).to_numpy()


sec_dev = sector_shift(ids, ref["test"])


def ewm_level(test: str, h: float = 4) -> pd.DataFrame:
    tr, va, te = corpus.masks(test)
    hist = frame[tr | va].sort_values("date")
    w = 0.5 ** (hist.groupby("ticker").cumcount(ascending=False) / h)
    lvl = hist[LABELS].mul(w, axis=0).groupby(hist["ticker"]).sum().div(w.groupby(hist["ticker"]).sum(), axis=0)
    t = frame.loc[te]
    return lvl.reindex(t["ticker"]).set_index(t["call_id"])


recent = pd.concat([ewm_level(t) for t in tests]).loc[ids].to_numpy() - base
firm_true = firm_split(true_res)[0]
firm_recent = firm_split(recent)[0]


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.mean([np.corrcoef(a[ok[:, j], j], b[ok[:, j], j])[0, 1] for j in range(a.shape[1])]))


def firm_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation across the 90 firms of their mean values, averaged over horizons."""
    fa = pd.DataFrame(a).groupby(tick).mean()
    fb = pd.DataFrame(b).groupby(tick).mean()
    return float(np.mean([np.corrcoef(fa[j], fb[j])[0, 1] for j in fa]))


def load_c(folder: str, seed: int) -> np.ndarray:
    p = pd.read_parquet(SRC / "results" / "preds" / "dec" / folder / f"seed{seed}.parquet").set_index("call_id")
    return p.loc[ids, LABELS].to_numpy() - base


def qmse(pred: np.ndarray) -> float:
    se = pd.DataFrame((pred - y) ** 2).groupby(ref["test"].to_numpy()).mean()
    return float(se.to_numpy().mean())


def call_err(pred: np.ndarray) -> np.ndarray:
    return ((pred - y) ** 2).mean(1)


firms = np.unique(tick)
draws = rng.integers(0, len(firms), (10000, len(firms)))


def ci(ea: np.ndarray, eb: np.ndarray) -> str:
    d = pd.Series(ea - eb).groupby(tick).mean().loc[firms].to_numpy()
    lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
    return f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


dec_rows = [{"model": "true residual", **decomp(true_res)},
            {"model": "sector shift (label only)", **decomp(np.nan_to_num(sec_dev))}]
cor_rows, mse_rows = [], []
e_stpev = call_err(base)
for name, folder in MODELS.items():
    cs = [load_c(folder, s) for s in SEEDS]
    dec_rows.append({"model": name, **pd.DataFrame([decomp(c) for c in cs]).mean().to_dict()})
    cor_rows.append({"model": name,
                     "c~sector_shift": np.mean([corr(c, sec_dev) for c in cs]),
                     "c~true_resid": np.mean([corr(c, true_res) for c in cs]),
                     "firm c~firm true resid": np.mean([firm_corr(c, true_res) for c in cs]),
                     "firm c~firm sector shift": np.mean([firm_corr(c, np.nan_to_num(sec_dev)) for c in cs]),
                     "firm c~recent-longrun": np.mean([firm_corr(c, recent) for c in cs])})
    parts = {"full": [], "within only": [], "firm only": []}
    for c in cs:
        m, w = firm_split(c)
        for k, v in (("full", c), ("within only", w), ("firm only", m)):
            parts[k].append(base + v)
    e = {k: np.mean([call_err(p) for p in v], axis=0) for k, v in parts.items()}
    mse_rows.append({"model": name, **{f"mse {k}": np.mean([qmse(p) for p in v]) for k, v in parts.items()},
                     "within - full": ci(e["within only"], e["full"]),
                     "firm - full": ci(e["firm only"], e["full"]),
                     "full - stpev": ci(e["full"], e_stpev),
                     "firm - stpev": ci(e["firm only"], e_stpev)})
for name, sig in (("sector shift", np.nan_to_num(sec_dev)), ("recent-longrun", recent)):
    cor_rows.append({"model": f"[label-only] {name}", "c~true_resid": corr(sig, true_res),
                     "firm c~firm true resid": firm_corr(sig, true_res)})
mse_rows.append({"model": "STPEV", "mse full": qmse(base)})
mse_rows.append({"model": "ORACLE STPEV + firm true mean resid", "mse full": qmse(base + firm_true)})

# d) probes on identity-split vectors
calls = pd.read_csv(SRC / "call_map.csv").sort_values("vector_row").reset_index(drop=True)
tr_rows, te_rows = calls["probe_split"].eq("train").to_numpy(), calls["probe_split"].eq("test").to_numpy()
lab_mean = truth.loc[calls["call_id"], LABELS].mean(1).to_numpy()
firm_level = pd.Series(lab_mean[tr_rows]).groupby(calls.loc[tr_rows, "ticker"].to_numpy()).mean()
quarter = {c: q for q, idx in ((t, frame.index[corpus.masks(t)[2]]) for t in splits)
           for c in frame.loc[idx, "call_id"]}
qs = [quarter.get(c) for c in calls["call_id"]]
shift_mean = np.nanmean(sector_shift(calls["call_id"], qs), axis=1)
targets = {
    "ticker": calls["ticker"].to_numpy(),
    "sector": calls["sector"].to_numpy(),
    "high vol firm": (calls["ticker"].map(firm_level) > firm_level.median()).to_numpy(),
    "sector shift > 0": np.where(np.isnan(shift_mean), np.nan, shift_mean > 0),
}


def probe(x: np.ndarray, t: np.ndarray, kind: str) -> float:
    ok = ~pd.isna(t)
    a, b = tr_rows & ok, te_rows & ok
    clf = (LogisticRegression(max_iter=2000) if kind == "linear"
           else MLPClassifier((512,), max_iter=500, early_stopping=False, random_state=0))
    model = make_pipeline(StandardScaler(), clf).fit(x[a], t[a].astype(str))
    return float((model.predict(x[b]) == t[b].astype(str)).mean())


probe_rows = [{"model": "chance (majority of probe test)",
               **{f"{k}": pd.Series(v[te_rows & ~pd.isna(v)].astype(str)).value_counts(normalize=True).iloc[0]
                  for k, v in targets.items()}}]
for name in ("M1 control", "rev 0.3", "rev 3", "conf 0.3", "conf 3"):
    for kind in ("linear", "mlp"):
        acc = {k: [] for k in targets}
        for s in SEEDS:
            x = np.load(SRC / "results" / "vectors" / "dec" / "identity_split" / MODELS[name] / f"seed{s}.npy",
                        allow_pickle=False)
            for k, t in targets.items():
                acc[k].append(probe(x, t, kind))
        probe_rows.append({"model": f"{name} ({kind})", **{k: np.mean(v) for k, v in acc.items()}})

OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
for fname, rows in (("decomposition", dec_rows), ("correlations", cor_rows), ("mse_ablation", mse_rows),
                    ("probes", probe_rows)):
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / f"{fname}.csv", index=False)
    print(f"\n== {fname}\n{t.round(4).to_string(index=False)}")
print(f"\nsector-shift signal missing for {np.isnan(sec_dev[:, 0]).sum()} of {len(ids)} test calls; "
      f"probe sector-shift label missing for {np.isnan(shift_mean).sum()} of {len(calls)} calls")
