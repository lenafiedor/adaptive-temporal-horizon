"""Does the local Lyapunov exponent (LLE) predict per-sample forecast error?

Companion to ftle_error_correlation.py and
ftle_baseline_predictors.py, with the same setup: validation split,
per-sample 10-step rollout error of fixed-horizon models (T = 1 and T = base_T)
averaged over seeds, Spearman correlations with moving-block bootstrap CIs.

Predictors (all on the model timestep dt, from the same one-step tangent maps,
integrated with RK4 substeps of --integration-dt as in the LM/WL datasets):

- lle       leading LLE at the start state (QR iteration, one step from x_m)
- lle_win   leading LLE averaged over the next base_T steps from x_m
- ftle      forward FTLE over base_T steps (the score LM uses)
- inst_rate largest eigenvalue of (J + J^T) / 2
- norm      distance from the attractor mean in normalized coordinates

The QR frame needs a transient to align with the backward Lyapunov vectors, so
the first --spinup states of the validation trajectory are dropped for all
predictors.

Also reported: partial rank correlation of the FTLE given the LLE and vice
versa (does either carry information the other does not?).

Usage (from repo root):
    .venv/bin/python -m scripts.thesis.lle_error_correlation
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from adaptive_horizon import config
from adaptive_horizon.dynamics.lyapunov import (
    compute_forward_ftle,
    compute_local_lyapunov,
    compute_step_tangent_maps,
)
from adaptive_horizon.dynamics.systems import get_system
from scripts.thesis.ftle_error_correlation import DTS, per_sample_errors

PREDICTORS = ("lle", "lle_win", "ftle", "inst_rate", "norm")


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return (r - r.mean()) / (r.std() + 1e-12)


def partial(a, b, given):
    """Partial correlation of a and b given one variable (all already ranked)."""
    X = np.column_stack([np.ones(len(a)), given])
    ra = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    rb = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    return float(np.corrcoef(ra, rb)[0, 1])


def statistics(preds, err):
    r = {k: rank(v) for k, v in preds.items()}
    e = rank(err)
    out = {f"rho_{k}": float(np.mean(r[k] * e)) for k in PREDICTORS}
    out["partial_ftle_given_lle"] = partial(r["ftle"], e, r["lle"])
    out["partial_lle_given_ftle"] = partial(r["lle"], e, r["ftle"])
    out["partial_ftle_given_lle_win"] = partial(r["ftle"], e, r["lle_win"])
    out["rho_lle_ftle"] = float(np.mean(r["lle"] * r["ftle"]))
    out["rho_lle_win_ftle"] = float(np.mean(r["lle_win"] * r["ftle"]))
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


def features(raw, system, stats, base_T, dt, integration_dt):
    sys = get_system(system)
    maps = compute_step_tangent_maps(
        raw, dt=dt, system=system, integration_dt=integration_dt
    )
    lle = compute_local_lyapunov(raw, dt=dt, tangent_maps=maps)[:, 0]
    ftle = compute_forward_ftle(raw, window=base_T, dt=dt, tangent_maps=maps)
    n = len(ftle)  # len(raw) - base_T
    kernel = np.ones(base_T) / base_T
    lle_win = np.convolve(lle, kernel, mode="valid")[:n]
    inst = np.array(
        [
            np.linalg.eigvalsh(0.5 * (J + J.T))[-1]
            for J in (sys.jacobian(*x) for x in raw[:n])
        ]
    )
    mean = np.asarray(stats["mean"], dtype=float)
    std = np.asarray(stats["std"], dtype=float) + 1e-8
    norm = np.linalg.norm((raw[:n] - mean) / std, axis=1)
    return {
        "lle": lle[:n],
        "lle_win": lle_win,
        "ftle": ftle,
        "inst_rate": inst,
        "norm": norm,
    }


def analyse(system, d, n_seeds, eval_T, spinup, block, n_boot, rng, integration_dt):
    dt = DTS[d]
    root = f"experiments/{system}/models/dt_{d}"
    lm = sorted(glob.glob(f"{root}/lm_200/adaptive/*.pt"))
    if not lm:
        return None
    base_T = torch.load(lm[0], weights_only=False, map_location="cpu")["metadata"][
        "adaptive"
    ]["base_T"]

    result = {
        "system": system,
        "dt": dt,
        "base_T": base_T,
        "spinup": spinup,
        "block": block,
        "integration_dt": integration_dt,
    }
    for label, T in (("fixed_T1", 1), ("fixed_baseT", base_T)):
        paths = sorted(glob.glob(f"{root}/fixed_200/fixed/mlp_T{T}_seed*.pt"))[:n_seeds]
        if not paths:
            continue
        errs = []
        for p in paths:
            e, raw = per_sample_errors(p, system, dt, eval_T)
            errs.append(e)
        stats = torch.load(paths[0], weights_only=False, map_location="cpu")[
            "metadata"
        ]["normalization_stats"]
        feats = features(raw.astype(float), system, stats, base_T, dt, integration_dt)
        n = min(len(feats["ftle"]), len(errs[0]))
        err = np.mean([e[:n].mean(axis=1) for e in errs], axis=0)[spinup:]
        preds = {k: v[spinup:n] for k, v in feats.items()}
        point = statistics(preds, err)
        ci = block_bootstrap(preds, err, block, n_boot, rng)
        result[label] = {k: {"est": v, "ci95": ci[k]} for k, v in point.items()}
        result[label]["n_seeds"] = len(paths)
        result[label]["n_states"] = len(err)
        result[label]["lle_mean"] = float(preds["lle"].mean())
        result[label]["lle_frac_negative"] = float((preds["lle"] < 0).mean())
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
    parser.add_argument("--spinup", type=int, default=500, help="QR transient (steps)")
    parser.add_argument(
        "--integration-dt",
        type=float,
        default=config.INTEGRATION_DT,
        help="RK4 substep for the tangent maps; the LM/WL datasets use config.INTEGRATION_DT."
        " Pass 0 for a single step of dt (as in the FTLE diagnostics).",
    )
    parser.add_argument("--block", type=int, default=1000)
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument(
        "--out", default="experiments/analysis/lle_error_correlation.json"
    )
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 1)
    rng = np.random.default_rng(0)
    results = []
    for system in args.systems:
        for d in args.dts:
            r = analyse(
                system,
                d,
                args.seeds,
                args.eval_T,
                args.spinup,
                args.block,
                args.boot,
                rng,
                args.integration_dt or None,
            )
            if r is None:
                continue
            results.append(r)
            for label in ("fixed_T1", "fixed_baseT"):
                if label not in r:
                    continue
                s = r[label]
                print(
                    f"{system:9}dt={r['dt']:<5}T_base={r['base_T']:<3}{label:12}"
                    + " ".join(f"{k}={fmt(s['rho_' + k])}" for k in PREDICTORS)
                    + f" | ftle|lle={fmt(s['partial_ftle_given_lle'])}"
                    + f" lle|ftle={fmt(s['partial_lle_given_ftle'])}"
                    + f" rho(lle,ftle)={s['rho_lle_ftle']['est']:+.2f}"
                    + f" rho(lle_win,ftle)={s['rho_lle_win_ftle']['est']:+.2f}"
                    + f" lle<0={s['lle_frac_negative']:.0%}",
                    flush=True,
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
