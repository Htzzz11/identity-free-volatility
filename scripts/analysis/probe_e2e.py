"""Ticker probe on the fine-tuned (e2e) call vectors, same method as scripts/analysis/probe.py.

e2e vectors exist only for the 1,080 test calls of 2021Q1-2023Q4, so every representation is
probed on those calls: per ticker, its last 4 of these calls (by date) are the probe test set,
the earlier ones the probe train set. Standardize + PCA-256 (fit on train), multinomial
logistic regression (C=1) and a 1-layer MLP (512). Also the between-ticker share of variance.
usage: python probe_e2e.py REPO
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

R = Path(sys.argv[1])
d = pd.read_csv(R / "data/raw/dec_repo/SameCompanySameSignal/dataset/DEC.csv", usecols=["id", "ticker", "day_earnings"])
z = np.load(R / "data/raw/dec_drive/Embeddings/openai/DEC.npz", allow_pickle=True)
assert (z["ids"] == d["id"].to_numpy()).all()
pos = {c: i for i, c in enumerate(d["id"])}

E = R / "results/preds_partial/dec/hier_e2e_deberta"
e2e = {}
for sd in sorted(E.glob("seed*")):
    ids, vecs = [], []
    for f in sorted(sd.glob("*.parquet")):
        p = pd.read_parquet(f)
        v = np.load(f.with_name(f.stem + ".vectors.npy"))
        assert len(p) == len(v), f
        ids += p["call_id"].tolist(); vecs.append(v)
    e2e[sd.name] = pd.DataFrame(np.concatenate(vecs), index=ids)

calls = sorted(set.intersection(*[set(v.index) for v in e2e.values()]), key=pos.get)
rows = np.array([pos[c] for c in calls])
sub = d.iloc[rows].reset_index(drop=True)
sub["date"] = pd.to_datetime(sub["day_earnings"])
rank = sub.groupby("ticker")["date"].rank(method="first")
n_per = sub.groupby("ticker")["id"].transform("count")
test = (rank > n_per - 4).to_numpy()
y, uniq = pd.factorize(sub["ticker"])
print(f"calls {len(calls)}, tickers {len(uniq)}, probe train {(~test).sum()}, probe test {test.sum()}, "
      f"calls per ticker min {n_per.min()} max {n_per.max()}")

embs = {f"e2e {k}": v.loc[calls].to_numpy(np.float32) for k, v in e2e.items()}
embs["openai (frozen)"] = z["embeddings"][rows].astype(np.float32)
embs["sonnet summary bge (frozen)"] = np.load(R / "data/processed/summaries/dec/claude-sonnet-5-5/emb_bge-m3.npy")[rows]
embs["random per call (control)"] = np.random.default_rng(0).random((len(calls), 256), dtype=np.float32)


def topk(P, yy, k):
    return np.mean([t in np.argsort(-p)[:k] for p, t in zip(P, yy)])


out = []
for name, X in embs.items():
    Xc = X - X.mean(0)
    cent = pd.DataFrame(X).groupby(y).transform("mean").to_numpy() - X.mean(0)
    sc = StandardScaler().fit(X[~test])
    Xtr, Xte = sc.transform(X[~test]), sc.transform(X[test])
    k = min(256, Xtr.shape[0], Xtr.shape[1])
    pca = PCA(k, random_state=0).fit(Xtr)
    Ptr, Pte = pca.transform(Xtr), pca.transform(Xte)
    lin = LogisticRegression(max_iter=3000, C=1.0).fit(Ptr, y[~test])
    mlp = MLPClassifier((512,), max_iter=500, alpha=1e-3, random_state=0).fit(Ptr, y[~test])
    Pl, Pm = lin.predict_proba(Pte), mlp.predict_proba(Pte)
    out.append({"representation": name, "dim": X.shape[1], "between_var_share": (cent ** 2).sum() / (Xc ** 2).sum(),
                "lin_top1": (Pl.argmax(1) == y[test]).mean(), "lin_top5": topk(Pl, y[test], 5),
                "mlp_top1": (Pm.argmax(1) == y[test]).mean(), "mlp_top5": topk(Pm, y[test], 5)})
    print(name, "done", flush=True)

pd.set_option("display.width", 200)
print(pd.DataFrame(out).round(3).to_string(index=False))
print(f"chance top1 {1 / len(uniq):.3f}, top5 {5 / len(uniq):.3f}")
