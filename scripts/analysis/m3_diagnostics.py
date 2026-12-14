"""DEC 2021-23 M3 diagnostics from saved predictions. Reads no transcript text.

uv run python scripts/analysis/m3_diagnostics.py
uv run python scripts/analysis/m3_diagnostics.py --model m3_l0.3

Use the all-call M1 produced by run_m3.py on the same cache as M3. Each
interval is pointwise, conditional on these seeds. No correction for selecting
a model from this grid. --model adds sector errors and candidate case studies.
"""
import argparse

import numpy as np
import pandas as pd

from identity_free_volatility import data
from identity_free_volatility.baselines import historical
from identity_free_volatility.data import LABELS
from identity_free_volatility.paths import RESULTS

ROOT = RESULTS / "preds/dec"
BASE = "hier_frozen_deberta"
M1 = BASE + "_m1"
SEEDS = (2021, 2022, 2023)
TESTS = [f"{year}Q{q}" for year in range(2021, 2024) for q in range(1, 5)]


def select(frame):
    subset = frame[frame["test"].isin(TESTS)]
    p = subset.set_index(["call_id", "test"])[LABELS].sort_index()
    if not p.index.is_unique:
        raise ValueError("Duplicate DEC call_id/test pairs")
    return p


def read_seeds(model, index):
    """Require the same three seeds and exact same call/quarter pairs for every model."""
    out = []
    for seed in SEEDS:
        if model == "hier_e2e_deberta":
            root = RESULTS / "preds_partial/dec" / model / f"seed{seed}"
            p = pd.concat([pd.read_parquet(root / f"{t}.parquet") for t in TESTS])
        else:
            p = pd.read_parquet(ROOT / model / f"seed{seed}.parquet")
        p = select(p)
        if not p.index.equals(index) or not np.isfinite(p.to_numpy()).all():
            raise ValueError(f"{model} seed {seed}: missing, extra or invalid DEC predictions")
        out.append(p.to_numpy())
    return np.stack(out)


def call_mse(preds, truth):
    """Per-call squared errors, averaged over seeds and horizons after squaring."""
    return ((preds - truth) ** 2).mean(axis=(0, 2))


def decompose(preds, truth, quarters):
    """Cross-sectional MSE components, computed before averaging seeds and horizons."""
    rows = []
    raw_error = preds - truth
    for quarter in sorted(set(quarters)):
        err = raw_error[:, quarters == quarter, :]
        rows.append((quarter, (err.mean(axis=1) ** 2).mean(), err.var(axis=1).mean()))
    return pd.DataFrame(rows, columns=["test", "mean_sq", "variance"]).set_index("test")


def bootstrap(errors, tickers):
    """Resample entire companies with replacement, preserving paired calls."""
    by_ticker = errors.groupby(tickers, sort=True).mean()
    draws = np.random.default_rng(0).integers(0, len(by_ticker), (10_000, len(by_ticker)))
    rows = []
    for model in errors.columns:
        if model in ("M1", "STPEV"):
            continue
        for baseline in ("M1", "STPEV"):
            d = (by_ticker[model] - by_ticker[baseline]).to_numpy()
            lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
            rows.append((model, baseline, d.mean(), lo, hi))
    return pd.DataFrame(rows, columns=["model", "baseline", "delta_mse", "lo95", "hi95"])


def main():
    folders = {p.name.removeprefix(M1 + "_"): p.name for p in sorted(ROOT.glob(M1 + "_m3*_l*"))
               if p.is_dir()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(folders), help="Include sector and call diagnostics")
    args = parser.parse_args()
    if not folders:
        parser.error("No DEC M3 residual prediction folders found")
    corpus = data.load_dec()
    ref = select(historical.stpev(corpus))
    meta = corpus.frame.set_index("call_id").loc[ref.index.get_level_values("call_id")].copy()
    meta.index = ref.index
    truth = meta[LABELS].to_numpy()
    errors = pd.DataFrame(index=ref.index)
    errors["STPEV"] = call_mse(ref.to_numpy()[None], truth)
    errors["M1"] = call_mse(read_seeds(M1, ref.index), truth)
    quarters = ref.index.get_level_values("test")
    baseline = decompose(ref.to_numpy()[None], truth, quarters)
    components = {}
    for name, folder in folders.items():
        preds = read_seeds(folder, ref.index)
        errors[name] = call_mse(preds, truth)
        components[name] = decompose(preds, truth, quarters) - baseline
        if name == args.model:
            correction = preds.mean(axis=0) - ref.to_numpy()

    print("Paired ticker bootstrap, model minus baseline, 10,000 draws (pointwise 95% intervals)")
    print(bootstrap(errors, meta["ticker"]).round(6).to_string(index=False))

    print("\nChange in squared mean error and cross-company error variance vs STPEV")
    print(pd.DataFrame({k: v.mean() for k, v in components.items()}).T.round(6).to_string())
    if args.model:
        model = args.model
        print(f"\n{model} change by quarter vs STPEV")
        print(components[model].round(6).to_string())
        errors["frozen"] = call_mse(read_seeds(BASE, ref.index), truth)
        sector = errors[["STPEV", "frozen", "M1", model]].groupby(meta["sector"])
        print("\nSector MSE (mean over calls)")
        print(sector.mean().assign(calls=sector.size()).round(5).to_string())

        cases = meta[["ticker", "sector"]].copy()
        cases["mean_abs_move"] = np.abs(correction).mean(axis=1)
        cases["mean_move"] = correction.mean(axis=1)
        cases["mean_actual_minus_stpev"] = (truth - ref.to_numpy()).mean(axis=1)
        cases["delta_mse"] = errors[model] - errors["STPEV"]
        print(f"\n{model}: largest absolute corrections to STPEV (seed mean, then across horizons)")
        print(cases.nlargest(5, "mean_abs_move").round(5).to_string())

    try:
        e2e = read_seeds("hier_e2e_deberta", ref.index)
    except FileNotFoundError as exc:
        print(f"\nSkipping quarterly comparison, missing end-to-end predictions: {exc.filename}")
        return
    # Balanced DEC: averaging STPEV over companies yields the expanding historical
    # mean of quarterly market averages. All statistics here average four horizons.
    quarterly = errors[["STPEV"]].assign(e2e=call_mse(e2e, truth), actual=truth.mean(axis=1),
                                         history=ref.mean(axis=1)).groupby(level="test").mean()
    quarterly["market_move"] = quarterly["actual"] - quarterly["history"]
    quarterly["delta_mse"] = quarterly["e2e"] - quarterly["STPEV"]
    print("\nQuarterly MSE and DEC mean log volatility vs all earlier quarters")
    print("delta_mse, mean_sq and variance are changes from STPEV to e2e.")
    print(quarterly.join(decompose(e2e, truth, quarters) - baseline).round(5).to_string())


if __name__ == "__main__":
    main()
