"""Summarize the spread sweep (run_spread_sweep.sh).

For every spread directory and variant (lm, lmr, lmi, lmir), all seeds are
rolled out on the validation split. The script reports, per variant, the
10-step MSE (median over seeds; per-seed mean over samples) overall and within
the FTLE groups that the mapping separates (z > 0.5 = high, z < -0.5 = low),
with the FTLE score computed as in training (window = base_T).

The hypothesis "local instability matters" predicts that a mapped variant
beats its own permuted control (lm vs lmr, lmi vs lmir), increasingly so as the
spread grows.

Usage (from repo root): .venv/bin/python -m scripts.thesis.analyze_spread_sweep [--roots DIR ...]
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from adaptive_horizon import config
from adaptive_horizon.dynamics.lyapunov import compute_forward_ftle
from adaptive_horizon.training.methods import adaptive_method_abbreviation
from scripts.thesis.ftle_error_correlation import per_sample_errors

CONTROLS = {"lm": "lmr", "lmi": "lmir"}


def load_variants(root):
    variants = defaultdict(list)
    for path in sorted(glob.glob(f"{root}/**/adaptive_mlp_*.pt", recursive=True)):
        meta = torch.load(path, weights_only=False, map_location="cpu")["metadata"]
        a = meta["adaptive"]
        name = adaptive_method_abbreviation(
            a["method"],
            a.get("random_horizons", False),
            a.get("invert_horizons", False),
        )
        variants[name].append((path, meta))
    return variants


def analyse_root(root, eval_T):
    variants = load_variants(root)
    if not variants:
        return None
    _, meta = next(iter(variants.values()))[0]
    a = meta["adaptive"]
    system, dt, base_T = meta["system"], meta["dt"], a["base_T"]

    first = next(iter(variants.values()))[0][0]
    _, raw = per_sample_errors(first, system, dt, eval_T)
    ftle = compute_forward_ftle(raw, window=base_T, dt=dt, system=system)
    n = min(len(ftle), len(raw) - eval_T)
    z = (ftle[:n] - ftle[:n].mean()) / (ftle[:n].std() + 1e-8)
    groups = {"all": np.ones(n, bool), "high": z > 0.5, "low": z < -0.5}

    result = {
        "root": str(root),
        "system": system,
        "dt": dt,
        "base_T": base_T,
        "spread": a.get("spread", a.get("variance")),
        "T_range": [a["min_T"], a["max_T"]],
        "variants": {},
    }
    for name, models in sorted(variants.items()):
        per_seed = defaultdict(list)
        for path, _ in models:
            err, _ = per_sample_errors(path, system, dt, eval_T)
            err = err[:n].mean(axis=1)
            for g, mask in groups.items():
                if mask.any():
                    per_seed[g].append(float(err[mask].mean()))
        result["variants"][name] = {
            "n_seeds": len(models),
            "mean_train_T": float(
                np.mean([m["adaptive"]["mean_train_T"] for _, m in models])
            ),
            **{f"{g}_median": float(np.median(v)) for g, v in per_seed.items()},
            **{f"{g}_seeds": v for g, v in per_seed.items()},
        }
    for mapped, control in CONTROLS.items():
        v = result["variants"]
        if mapped in v and control in v:
            result[f"{mapped}_vs_{control}"] = {
                g: (v[mapped][f"{g}_median"] - v[control][f"{g}_median"])
                / v[control][f"{g}_median"]
                for g in groups
                if f"{g}_median" in v[mapped] and f"{g}_median" in v[control]
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--roots",
        nargs="+",
        default=sorted(glob.glob("experiments/*/models/dt_*/spread_sweep/s*")),
    )
    parser.add_argument("--eval-T", type=int, default=config.MAX_EVAL_T)
    parser.add_argument("--out", default="experiments/analysis/spread_sweep.json")
    args = parser.parse_args()

    results = []
    for root in args.roots:
        r = analyse_root(root, args.eval_T)
        if r is None:
            continue
        results.append(r)
        line = f"{r['system']:9}dt={r['dt']:<5} spread={r['spread']} T={r['T_range']}"
        for name, v in r["variants"].items():
            line += f" | {name}({v['n_seeds']}) {v['all_median']:.4g}"
        for key in ("lm_vs_lmr", "lmi_vs_lmir"):
            if key in r:
                line += f" | {key} " + " ".join(
                    f"{g}={100 * x:+.1f}%" for g, x in r[key].items()
                )
        print(line, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
