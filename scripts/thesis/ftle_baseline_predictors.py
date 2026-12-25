"""Is FTLE a better predictor of per-sample forecast error than trivial features?

Robustness check for ftle_error_correlation.py. On the validation
split, the per-sample 10-step rollout error (averaged over seeds of a fixed-T
model) is related to:

- ftle        forward FTLE over base_T steps (the score LM uses)
- inst_rate   instantaneous expansion rate: largest eigenvalue of (J + J^T) / 2
- speed       |f(x)| in normalized coordinates
- norm        |x| in normalized coordinates (distance from the attractor mean)

Reported with moving-block bootstrap 95% CIs (consecutive start states overlap,
so i.i.d. resampling would understate the uncertainty):

- Spearman rho of each predictor with the error
- partial rho of FTLE given the three baselines (rank residuals)
- R^2 of a rank regression on the baselines, and its gain when FTLE is added

Usage (from repo root): .venv/bin/python -m scripts.thesis.ftle_baseline_predictors [--block 1000 --boot 500]
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_horizon import config
from adaptive_horizon.dynamics.lyapunov import compute_forward_ftle
from adaptive_horizon.dynamics.systems import get_system
from scripts.thesis.ftle_error_correlation import DTS, per_sample_errors

BASELINES = ("inst_rate", "speed", "norm")
PREDICTORS = ("ftle", *BASELINES)


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return (r - r.mean()) / (r.std() + 1e-12)


def residual(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return y - X1 @ beta


def r2(y, X):
    res = residual(y, X)
    return 1 - res.var() / y.var()


def statistics(preds, err):
    """All statistics on one (possibly resampled) set of samples."""
    ranks = {k: rank(v) for k, v in preds.items()}
    e = rank(err)
    out = {f"rho_{k}": float(np.mean(ranks[k] * e)) for k in PREDICTORS}
    B = np.column_stack([ranks[k] for k in BASELINES])
    rf, re = residual(ranks["ftle"], B), residual(e, B)
    out["partial_rho_ftle"] = float(np.corrcoef(rf, re)[0, 1])
    out["r2_baselines"] = float(r2(e, B))
    out["r2_with_ftle"] = float(r2(e, np.column_stack([B, ranks["ftle"]])))
    out["r2_gain_ftle"] = out["r2_with_ftle"] - out["r2_baselines"]
    out["r2_ftle_only"] = float(r2(e, ranks["ftle"][:, None]))
    return out


def block_bootstrap(preds, err, block, n_boot, rng):
    n = len(err)
    n_blocks = int(np.ceil(n / block))
    draws = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        draws.append(statistics({k: v[idx] for k, v in preds.items()}, err[idx]))
    return {
        k: [float(np.percentile([d[k] for d in draws], q)) for q in (2.5, 97.5)]
        for k in draws[0]
    }


def features(raw, system, stats, base_T, dt):
    sys = get_system(system)
    mean = np.asarray(stats["mean"], dtype=float)
    std = np.asarray(stats["std"], dtype=float) + 1e-8
    ftle = compute_forward_ftle(raw, window=base_T, dt=dt, system=system)
    inst, speed = np.empty(len(raw)), np.empty(len(raw))
    for i, x in enumerate(raw):
        J = sys.jacobian(*x)
        inst[i] = np.linalg.eigvalsh(0.5 * (J + J.T))[-1]
        speed[i] = np.linalg.norm(sys.rhs(x) / std)
    norm = np.linalg.norm((raw - mean) / std, axis=1)
    return {"ftle": ftle, "inst_rate": inst, "speed": speed, "norm": norm}


def analyse(system, d, n_seeds, eval_T, block, n_boot, rng):
    dt = DTS[d]
    lm = sorted(glob.glob(f"experiments/{system}/models/dt_{d}/lm_200/adaptive/*.pt"))
    if not lm:
        return None
    base_T = torch.load(lm[0], weights_only=False, map_location="cpu")["metadata"][
        "adaptive"
    ]["base_T"]

    result = {"system": system, "dt": dt, "base_T": base_T, "block": block}
    for label, T in (("fixed_T1", 1), ("fixed_baseT", base_T)):
        paths = sorted(
            glob.glob(
                f"experiments/{system}/models/dt_{d}/fixed_200/fixed/mlp_T{T}_seed*.pt"
            )
        )[:n_seeds]
        if not paths:
            continue
        errs = []
        for p in paths:
            e, raw = per_sample_errors(p, system, dt, eval_T)
            errs.append(e)
        stats = torch.load(paths[0], weights_only=False, map_location="cpu")[
            "metadata"
        ]["normalization_stats"]
        feats = features(raw.astype(float), system, stats, base_T, dt)
        n = min(len(feats["ftle"]), len(errs[0]))
        err = np.mean([e[:n].mean(axis=1) for e in errs], axis=0)
        preds = {k: v[:n] for k, v in feats.items()}
        point = statistics(preds, err)
        ci = block_bootstrap(preds, err, block, n_boot, rng)
        result[label] = {k: {"est": v, "ci95": ci[k]} for k, v in point.items()}
        result[label]["n_seeds"] = len(paths)
    return result


def fmt(s):
    return f"{s['est']:+.2f} [{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--systems", nargs="+", default=["lorenz", "rossler", "lorenz96"]
    )
    parser.add_argument("--dts", nargs="+", default=list(DTS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval-T", type=int, default=config.MAX_EVAL_T)
    parser.add_argument(
        "--block", type=int, default=1000, help="bootstrap block length (steps)"
    )
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument(
        "--out", default="experiments/analysis/ftle_baseline_predictors.json"
    )
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    results = []
    for system in args.systems:
        for d in args.dts:
            r = analyse(system, d, args.seeds, args.eval_T, args.block, args.boot, rng)
            if r is None:
                continue
            results.append(r)
            for label in ("fixed_T1", "fixed_baseT"):
                if label not in r:
                    continue
                s = r[label]
                print(
                    f"{system:9}dt={r['dt']:<5}{label:12}"
                    + " ".join(f"{k}={fmt(s['rho_' + k])}" for k in PREDICTORS)
                    + f" | partial_ftle={fmt(s['partial_rho_ftle'])}"
                    + f" R2 base={s['r2_baselines']['est']:.2f}"
                    + f" +ftle={fmt(s['r2_gain_ftle'])}"
                    + f" ftle_only={s['r2_ftle_only']['est']:.2f}",
                    flush=True,
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
