"""M1 and M3 on the frozen hierarchical model: lambda grid, rolling quarters and
the identity probe.

  uv run python scripts/run_m3.py --corpus dec                          # M1 + M3 grid, both modes
  uv run python scripts/run_m3.py --corpus dec --target raw --lambdas 0 1   # standard and raw-target M3
  uv run python scripts/run_m3.py --corpus dec --report                 # tables only
  uv run python scripts/run_m3.py --corpus dec --lambdas 1 --seeds 2021 --only 2021Q1   # smoke, writes nothing

Needs the frozen chunk cache (scripts/encode_chunks.py). Model names:
  hier_frozen_deberta              raw target, no adversary (the standard model)
  hier_frozen_deberta_m1           residual target
  hier_frozen_deberta_m1_m3_l<λ>   residual target + adversary with final weight λ
  hier_frozen_deberta_m3_l<λ>      raw target + adversary (ablation)
  ..._m3c_l<λ>                     same with --adv-loss confusion instead of gradient
                                   reversal (see models/hier.py)

Modes (both by default):
  rolling   one model per test quarter, as run_hier.py. Predictions go to
            results/preds/<corpus>/<name>/seed<k>.parquet, so evaluate.summarize
            scores them next to the baselines; per-quarter kept epoch, val MSE
            and adversary accuracy to results/m3/<corpus>/rolling/<name>/.
  identity  one model per seed on the identity split (per ticker: calls 1-12
            train, 13-15 early stopping, 16+ never seen), then fresh probes of
            increasing capacity fit on calls 1-15 and tested on 16+. Vectors to
            results/vectors/<corpus>/identity_split/<name>/, probe results to
            results/m3/<corpus>/identity/<name>/.
Finished (name, seed, mode) results are skipped unless --overwrite.
For paired DEC bootstrap intervals run: uv run python scripts/analysis/m3_diagnostics.py
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from identity_free_volatility import data, evaluate, identity
from identity_free_volatility.baselines import historical
from identity_free_volatility.baselines.mlp import pick_device
from identity_free_volatility.models import chunks as chunk_cache
from identity_free_volatility.models import hier
from identity_free_volatility.paths import RESULTS

BASE = "hier_frozen_deberta"
LAMBDAS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]


def model_name(target: str, lam: float, adv_loss: str = "reverse") -> str:
    name = BASE + ("_m1" if target == "residual" else "")
    tag = "_m3_l" if adv_loss == "reverse" else "_m3c_l"
    return name + (f"{tag}{lam:g}" if lam > 0 else "")


def parse_name(name: str) -> tuple[str, str, float]:
    target = "residual" if name.startswith(BASE + "_m1") else "raw"
    adv_loss = "confusion" if "_m3c_l" in name else "reverse" if "_m3_l" in name else "none"
    lam = float(name.rsplit("_l", 1)[-1]) if adv_loss != "none" else 0.0
    return target, adv_loss, lam


def _dump(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def run_rolling(corpus, vecs, name, target, lam, seed, device, args) -> None:
    pred_file = RESULTS / "preds" / corpus.name / name / f"seed{seed}.parquet"
    if pred_file.exists() and not args.overwrite and not args.only:
        print(f"== rolling {name} seed {seed}: done already, skipping")
        return
    print(f"== rolling {name} seed {seed}", flush=True)
    t0, info = time.time(), []
    preds, _ = hier.run(corpus, vecs, seed, device, tests=args.only, log=lambda s: print(s, flush=True),
                        target=target, adv_lambda=lam, ramp_epochs=args.ramp_epochs, adv_loss=args.adv_loss,
                        info=info)
    print(f"  done in {time.time() - t0:.0f}s")
    if args.only:   # smoke test: nothing is written
        return
    evaluate.save_preds(corpus, name, seed, preds)
    _dump(RESULTS / "m3" / corpus.name / "rolling" / name / f"seed{seed}.json", info)


def run_identity(corpus, vecs, name, target, lam, seed, device, args) -> None:
    out = RESULTS / "m3" / corpus.name / "identity" / name / f"seed{seed}.json"
    if out.exists() and not args.overwrite and not args.only:
        print(f"== identity {name} seed {seed}: done already, skipping")
        return
    print(f"== identity {name} seed {seed}", flush=True)
    t0 = time.time()
    split = identity.identity_split(corpus)
    vectors, info = hier.identity_run(corpus, vecs, seed, device, split, target=target,
                                      adv_lambda=lam, ramp_epochs=args.ramp_epochs, adv_loss=args.adv_loss)
    tr, va, held = split
    res = identity.probe(vectors, hier.ticker_ids(corpus), tr | va, held)
    info.update(res)
    print("  " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()))
    print(f"  done in {time.time() - t0:.0f}s")
    if args.only:
        return
    vec_file = RESULTS / "vectors" / corpus.name / "identity_split" / name / f"seed{seed}.npy"
    vec_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(vec_file, vectors)
    _dump(out, info)


def report(corpus) -> None:
    years = (2021, 2022, 2023) if corpus.name == "dec" else (2021, 2022, 2023, 2024)
    tests = [t for t in corpus.splits if int(t[:4]) in years]
    preds_root = RESULTS / "preds" / corpus.name
    names = sorted(p.name for p in preds_root.glob(BASE + "*") if p.is_dir() and "e2e" not in p.name) \
        if preds_root.exists() else []
    names = sorted(set(names) | {p.name for p in (RESULTS / "m3" / corpus.name / "identity").glob("*")},
                   key=lambda n: (lambda t, a, l: (t, ["none", "reverse", "confusion"].index(a), l))(*parse_name(n)))
    if not names:
        print("nothing to report yet")
        return
    summary = evaluate.summarize(corpus, years).set_index("model")
    ref = historical.stpev(corpus)
    rows = []
    for name in names:
        target, adv_loss, lam = parse_name(name)
        row = {"model": name, "target": target, "adv_loss": adv_loss, "lambda": lam}
        if name in summary.index:
            s = summary.loc[name]
            row.update(seeds=int(s["seeds"]), mse=s["mse"], mse_std=s["mse_std"], r2_oos=s["r2_oos"],
                       rho_within=s["rho_within"])
            preds = [pd.read_parquet(f) for f in sorted((preds_root / name).glob("seed*.parquet"))]
            row["ticker_share"] = np.mean([identity.ticker_share(corpus, p, tests) for p in preds])
            if target == "residual":
                row["ticker_share_resid"] = np.mean([
                    identity.residual_ticker_share(corpus, p, ref, tests) for p in preds])
        roll = [json.loads(f.read_text()) for f in sorted((RESULTS / "m3" / corpus.name / "rolling" / name).glob("seed*.json"))]
        if roll:
            q = pd.DataFrame([r for seed in roll for r in seed])
            q = q[q["test"].isin(tests)]
            row["val_mse_z"] = q["val_mse"].mean()
            row["adv_train_acc"] = q["adv_train_acc"].mean()
        ident = [json.loads(f.read_text()) for f in sorted((RESULTS / "m3" / corpus.name / "identity" / name).glob("seed*.json"))]
        if ident:
            d = pd.DataFrame(ident).mean(numeric_only=True)
            row.update({f"probe_{k}": d[f"{k}_top1"] for k in identity.PROBES})
            row.update(probe_seeds=len(ident), adv_heldout_acc=d["adv_heldout_acc"], vec_between_share=d["between_share"])
        rows.append(row)
    print(f"\n### {corpus.name}: frozen hierarchical model, test quarters {years[0]}-{years[-1]}\n")
    print("ticker_share_resid: ticker share of prediction minus STPEV, averaged over horizons and seeds.")
    print("mse/r2_oos/rho_within/ticker_share: rolling quarters. val_mse_z: mean val MSE on the z-scored")
    print("training target (compare within one target only). probe_*: top-1 of fresh probes on the identity")
    print("split, chance 1/#tickers. adv_*: the model's own adversary.\n")
    print(pd.DataFrame(rows).round(3).to_markdown(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["dec", "strux"], required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023])
    ap.add_argument("--target", choices=["raw", "residual"], default="residual")
    ap.add_argument("--lambdas", nargs="+", type=float, default=LAMBDAS)
    ap.add_argument("--mode", choices=["rolling", "identity", "both"], default="both")
    ap.add_argument("--ramp-epochs", type=int, default=10)
    ap.add_argument("--adv-loss", choices=["reverse", "confusion"], default="reverse",
                    help="encoder objective against the ticker adversary (models/hier.py)")
    ap.add_argument("--only", nargs="+", help="smoke test: rolling on these quarters only, nothing written")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    corpus = data.load_corpus(args.corpus)
    if not args.report:
        try:
            vecs = chunk_cache.load_chunks(corpus)
        except FileNotFoundError as e:
            raise SystemExit(f"frozen chunk cache incomplete ({e.filename}); "
                             f"run: uv run python scripts/encode_chunks.py --corpus {args.corpus}")
        device = torch.device(args.device) if args.device else pick_device()
        print(f"{corpus.name}: {len(vecs)} calls, device {device}, target {args.target}, "
              f"adv loss {args.adv_loss}, lambdas {args.lambdas}")
        for lam in args.lambdas:
            name = model_name(args.target, lam, args.adv_loss)
            for seed in args.seeds:
                if args.mode in ("rolling", "both"):
                    run_rolling(corpus, vecs, name, args.target, lam, seed, device, args)
                if args.mode in ("identity", "both") and not args.only:
                    run_identity(corpus, vecs, name, args.target, lam, seed, device, args)
    if not args.only:
        report(corpus)


if __name__ == "__main__":
    main()
