"""Compare error-truncated models against fixed-horizon and LM baselines.

Metric: validation MSE averaged over rollout steps 1..eval_T (normalized
coordinates), one value per model. Groups are summarized by the median and
interquartile range over seeds. The best fixed T is picked on the same
validation set, which favours the baseline.

For each tolerance, a seed-bootstrap 95% CI of the relative median difference
to the best fixed T is reported (negative = error-truncated is better).

Usage (from repo root): .venv/bin/python -m scripts.thesis.analyze_truncation_sweep [--combos lorenz96:1 lorenz:05]
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import torch

from adaptive_horizon import config
from scripts.thesis.ftle_error_correlation import DTS, per_sample_errors


def model_mse(paths, system, dt, eval_T):
    return [float(per_sample_errors(p, system, dt, eval_T)[0].mean()) for p in paths]


def summary(values):
    v = np.asarray(values)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": len(v), "median": float(med), "q1": float(q1), "q3": float(q3)}


def boot_rel_diff(a, b, rng, n_boot=2000):
    a, b = np.asarray(a), np.asarray(b)
    diffs = [
        np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) - 1
        for _ in range(n_boot)
    ]
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def analyse(system, d, eval_T, rng):
    dt = DTS[d]
    root = f"experiments/{system}/models/dt_{d}"
    groups = {}
    for T in range(1, config.MAX_TRAIN_T + 1):
        paths = sorted(glob.glob(f"{root}/fixed_200/fixed/mlp_T{T}_seed*.pt"))
        groups[f"fixed_T{T}"] = model_mse(paths, system, dt, eval_T)
    groups["lm"] = model_mse(
        sorted(glob.glob(f"{root}/lm_200/adaptive/*.pt")), system, dt, eval_T
    )
    effective_T = {}
    for run_dir in sorted(glob.glob(f"{root}/error_truncated/*_*")):
        # tol_<x> -> et_<x> (absolute tolerance), growth_<k> -> etg_<k>
        kind, value = re.search(r"(tol|growth)_(.+)$", run_dir).groups()
        label = f"{'et' if kind == 'tol' else 'etg'}_{value}"
        paths = sorted(glob.glob(f"{run_dir}/adaptive/*.pt"))
        if not paths:
            continue
        groups[label] = model_mse(paths, system, dt, eval_T)
        effective_T[label] = float(
            np.mean(
                [
                    torch.load(p, weights_only=False, map_location="cpu")["metadata"][
                        "adaptive"
                    ]["effective_T_per_epoch"][-1]
                    for p in paths
                ]
            )
        )

    stats = {k: summary(v) for k, v in groups.items() if v}
    fixed = {k: v for k, v in stats.items() if k.startswith("fixed_")}
    best_fixed = min(fixed, key=lambda k: fixed[k]["median"])
    comparisons = {
        k: {
            "rel_median_diff": stats[k]["median"] / stats[best_fixed]["median"] - 1,
            "ci95": boot_rel_diff(groups[k], groups[best_fixed], rng),
        }
        for k in stats
        if k.startswith(("et_", "etg_")) or k == "lm"
    }
    return {
        "system": system,
        "dt": dt,
        "best_fixed": best_fixed,
        "stats": stats,
        "final_effective_T": effective_T,
        "vs_best_fixed": comparisons,
        "values": groups,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--combos", nargs="+", default=["lorenz96:1", "lorenz:05"])
    parser.add_argument("--eval-T", type=int, default=config.MAX_EVAL_T)
    parser.add_argument("--out", default="experiments/analysis/truncation_sweep.json")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    results = []
    for combo in args.combos:
        system, d = combo.split(":")
        r = analyse(system, d, args.eval_T, rng)
        results.append(r)
        print(f"\n{system} dt={r['dt']}  (best fixed: {r['best_fixed']})")
        for k, s in r["stats"].items():
            line = f"  {k:12} n={s['n']:<3} median={s['median']:.5f} IQR=[{s['q1']:.5f}, {s['q3']:.5f}]"
            if k in r["vs_best_fixed"]:
                c = r["vs_best_fixed"][k]
                line += (
                    f"  vs best fixed {100 * c['rel_median_diff']:+6.1f}% "
                    f"[{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}]"
                )
            if k in r["final_effective_T"]:
                line += f"  final eff. T={r['final_effective_T'][k]:.2f}"
            print(line, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
