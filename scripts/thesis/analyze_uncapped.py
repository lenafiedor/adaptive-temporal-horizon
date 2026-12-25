"""Fixed T beyond the T=10 cap and error truncation with T_max=30.

Per model: MSE (normalized coordinates) averaged over rollout steps 1..H for
H in --horizons, on the validation split. Groups are summarized by median and
IQR over seeds; for each H, the best fixed T is picked on the same data and
truncation groups get a seed-bootstrap 95% CI of the relative median
difference to it (negative = better).

Usage (from repo root): .venv/bin/python -m scripts.thesis.analyze_uncapped [--combos lorenz:05 rossler:1]
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from scripts.thesis.analyze_truncation_sweep import boot_rel_diff, summary
from scripts.thesis.ftle_error_correlation import DTS, per_sample_errors


def model_curves(paths, system, dt, max_H):
    """Per model, mean MSE over steps 1..H for H = 1..max_H."""
    out = []
    for p in paths:
        e = per_sample_errors(p, system, dt, max_H)[0].mean(axis=0)
        out.append(np.cumsum(e) / np.arange(1, max_H + 1))
    return np.asarray(out)


def final_effective_T(paths):
    return float(
        np.mean(
            [
                torch.load(p, weights_only=False, map_location="cpu")["metadata"][
                    "adaptive"
                ]["effective_T_per_epoch"][-1]
                for p in paths
            ]
        )
    )


def analyse(system, d, horizons, rng):
    dt = DTS[d]
    root = f"experiments/{system}/models/dt_{d}"
    max_H = max(horizons)
    groups, eff_T = {}, {}
    for T in range(1, 11):
        groups[f"fixed_T{T}"] = sorted(
            glob.glob(f"{root}/fixed_200/fixed/mlp_T{T}_seed*.pt")
        )
    for T in (12, 15, 20, 30):
        groups[f"fixed_T{T}"] = sorted(
            glob.glob(f"{root}/uncapped/fixed_200/fixed/mlp_T{T}_seed*.pt")
        )
    for run in sorted(glob.glob(f"{root}/uncapped/et_tol_*")):
        groups[f"et30_{run.rsplit('_', 1)[1]}"] = sorted(
            glob.glob(f"{run}/adaptive/*.pt")
        )
    for run in sorted(glob.glob(f"{root}/error_truncated/tol_*")):
        tol = run.rsplit("_", 1)[1]
        if float(tol) >= 0.3:
            groups[f"et10_{tol}"] = sorted(glob.glob(f"{run}/adaptive/*.pt"))
    groups = {k: v for k, v in groups.items() if v}
    curves = {k: model_curves(v, system, dt, max_H) for k, v in groups.items()}
    for k, v in groups.items():
        if k.startswith("et"):
            eff_T[k] = final_effective_T(v)

    by_H = {}
    for H in horizons:
        vals = {k: c[:, H - 1] for k, c in curves.items()}
        stats = {k: summary(v) for k, v in vals.items()}
        fixed = [k for k in stats if k.startswith("fixed_")]
        best = min(fixed, key=lambda k: stats[k]["median"])
        best_capped = min(
            (k for k in fixed if int(k[7:]) <= 10), key=lambda k: stats[k]["median"]
        )
        comps = {
            k: {
                "rel_median_diff": stats[k]["median"] / stats[best]["median"] - 1,
                "ci95": boot_rel_diff(vals[k], vals[best], rng),
            }
            for k in stats
            if k.startswith("et")
        }
        by_H[H] = {
            "best_fixed": best,
            "best_fixed_T_le_10": best_capped,
            "stats": stats,
            "vs_best_fixed": comps,
            "values": {k: v.tolist() for k, v in vals.items()},
        }
    return {"system": system, "dt": dt, "final_effective_T": eff_T, "by_H": by_H}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--combos", nargs="+", default=["lorenz:05", "rossler:1"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[10, 20, 30])
    parser.add_argument("--out", default="experiments/analysis/uncapped.json")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    results = []
    for combo in args.combos:
        system, d = combo.split(":")
        r = analyse(system, d, args.horizons, rng)
        results.append(r)
        for H, h in r["by_H"].items():
            print(
                f"\n{system} dt={r['dt']} eval H={H}  best fixed: {h['best_fixed']} "
                f"(best T<=10: {h['best_fixed_T_le_10']})"
            )
            for k, s in h["stats"].items():
                line = (
                    f"  {k:12} n={s['n']:<3} median={s['median']:.5f} "
                    f"IQR=[{s['q1']:.5f}, {s['q3']:.5f}]"
                )
                if k in h["vs_best_fixed"]:
                    c = h["vs_best_fixed"][k]
                    line += (
                        f"  vs best {100 * c['rel_median_diff']:+6.1f}% "
                        f"[{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}]"
                        f"  eff.T={r['final_effective_T'][k]:.2f}"
                    )
                print(line, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
