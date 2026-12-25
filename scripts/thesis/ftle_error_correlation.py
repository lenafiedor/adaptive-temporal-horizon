"""Does the per-sample FTLE score predict per-sample forecast error?

Diagnostic for the LM (FTLE-assigned horizons) hypothesis. On the validation
split, each start state gets the same forward FTLE score LM uses for training
(window = base_T, from the LM checkpoint metadata). Each trained model is
rolled out from every start state, and the per-sample errors are compared
against the FTLE score:

- Spearman rho(FTLE, error) for fixed-horizon models at T = base_T.
- Error ratio between the FTLE groups LM shortens (z > 0.5) and lengthens
  (z < -0.5), i.e. the groups that spread = 1 actually separates.
- LM vs LM-random error within each FTLE group.

Usage (from repo root): .venv/bin/python -m scripts.thesis.ftle_error_correlation [--systems lorenz rossler]
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from adaptive_horizon import config
from adaptive_horizon.data.dataset import TrajectoryDataset
from adaptive_horizon.data.utils import default_split_gap
from adaptive_horizon.dynamics.lyapunov import compute_forward_ftle
from adaptive_horizon.evaluation.utils import load_model
from adaptive_horizon.training.loss import rollout_predictions

DTS = {"05": 0.05, "08": 0.08, "1": 0.1}


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def per_sample_errors(model_path, system, dt, eval_T):
    """Squared error per (sample, step) in normalized coordinates."""
    model, checkpoint = load_model(model_path)
    stats = checkpoint["metadata"]["normalization_stats"]
    ds = TrajectoryDataset(
        T=eval_T,
        dt=dt,
        system=system,
        split="val",
        split_gap=default_split_gap(eval_T),
        normalization_stats=stats,
    )
    inputs = torch.stack([s[0] for s in ds.samples])
    targets = torch.stack([s[1] for s in ds.samples])
    errs = []
    with torch.no_grad():
        for i in range(0, len(inputs), 8192):
            pred = rollout_predictions(model, inputs[i : i + 8192], eval_T)
            errs.append((pred - targets[i : i + 8192]).square().mean(dim=2))
    errs = torch.nan_to_num(torch.cat(errs), nan=1e6, posinf=1e6).numpy()
    return errs, ds.raw_trajectory.numpy()


def find_paths(system, d, pattern, n):
    paths = sorted(glob.glob(f"experiments/{system}/models/dt_{d}/{pattern}"))
    return paths[:n]


def analyse(system, d, n_seeds, eval_T):
    dt = DTS[d]
    lm_paths = find_paths(system, d, "lm_200/adaptive/*.pt", n_seeds)
    lmr_paths = find_paths(system, d, "lmr_200/adaptive/*.pt", n_seeds)
    if not lm_paths:
        return None
    meta = torch.load(lm_paths[0], weights_only=False, map_location="cpu")
    adaptive = meta["metadata"]["adaptive"]
    base_T = adaptive["base_T"]
    fixed_paths = find_paths(
        system, d, f"fixed_200/fixed/mlp_T{base_T}_seed*.pt", n_seeds
    )
    fixed1_paths = find_paths(system, d, "fixed_200/fixed/mlp_T1_seed*.pt", n_seeds)

    _, raw = per_sample_errors(lm_paths[0], system, dt, eval_T)
    ftle = compute_forward_ftle(raw, window=base_T, dt=dt, system=system)

    def collect(paths):
        out = []
        for p in paths:
            e, _ = per_sample_errors(p, system, dt, eval_T)
            n = min(len(e), len(ftle))
            out.append(e[:n])
        return out

    n = min(len(ftle), len(raw) - eval_T)
    f = ftle[:n]
    z = (f - f.mean()) / (f.std() + 1e-8)
    high, low = z > 0.5, z < -0.5

    result = {
        "system": system,
        "dt": dt,
        "base_T": base_T,
        "T_range": [adaptive["min_T"], adaptive["max_T"]],
        "ftle_cv": float(f.std() / abs(f.mean())),
        "frac_high": float(high.mean()),
        "frac_low": float(low.mean()),
    }

    windows = {"1step": 1, "baseT": base_T, f"{eval_T}step": eval_T}
    for label, paths in (("fixed_baseT", fixed_paths), ("fixed_T1", fixed1_paths)):
        errs = collect(paths)
        if not errs:
            continue
        for wname, w in windows.items():
            rhos, ratios = [], []
            for e in errs:
                ew = e[:n, :w].mean(axis=1)
                rhos.append(spearman(f, ew))
                ratios.append(ew[high].mean() / ew[low].mean())
            result[f"{label}_rho_{wname}"] = float(np.mean(rhos))
            result[f"{label}_rho_{wname}_sd"] = float(np.std(rhos))
            result[f"{label}_hi_lo_ratio_{wname}"] = float(np.mean(ratios))

    lm_errs, lmr_errs = collect(lm_paths), collect(lmr_paths)
    for wname, w in windows.items():
        for gname, g in (("high", high), ("mid", ~high & ~low), ("low", low)):
            lm = np.array([e[:n, :w].mean(axis=1)[g].mean() for e in lm_errs])
            lmr = np.array([e[:n, :w].mean(axis=1)[g].mean() for e in lmr_errs])
            # Seeds are not paired across methods; compare seed means.
            result[f"lm_vs_lmr_{wname}_{gname}_rel"] = float(
                (lm.mean() - lmr.mean()) / lmr.mean()
            )
            # Robust to the occasional diverging seed.
            result[f"lm_vs_lmr_{wname}_{gname}_rel_median"] = float(
                (np.median(lm) - np.median(lmr)) / np.median(lmr)
            )
            result[f"lm_vs_lmr_{wname}_{gname}_se"] = float(
                np.sqrt(lm.var(ddof=1) / len(lm) + lmr.var(ddof=1) / len(lmr))
                / lmr.mean()
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--systems", nargs="+", default=["lorenz", "rossler", "lorenz96"]
    )
    parser.add_argument("--dts", nargs="+", default=list(DTS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval-T", type=int, default=config.MAX_EVAL_T)
    parser.add_argument(
        "--out", default="experiments/analysis/ftle_error_correlation.json"
    )
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 1)
    results = []
    for system in args.systems:
        for d in args.dts:
            r = analyse(system, d, args.seeds, args.eval_T)
            if r is None:
                continue
            results.append(r)
            print(json.dumps(r), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
