"""ET tolerance sensitivity table of the thesis (tables/table_et_tolerance.tex).

For every system/dt column and tolerance, the pooled error of a group of models
is the median MSE over all (seed, T_val) pairs, T_val = 1..10, where the MSE at
T_val is averaged over the first T_val rollout steps and over the validation
samples (normalized coordinates). Each group is compared with the best 200-epoch
fixed-horizon model T*_all (chosen on the same pooled error): rel = median_ET /
median_fixed - 1, with a seed-bootstrap 95% interval (seeds of both groups
resampled independently).

Sources per tolerance:
  sweep  experiments/<system>/models/dt_<d>/error_truncated/tol_<x>/adaptive
  main   experiments/<system>/models/dt_<d>/et_200/adaptive  (used for the
         tolerance that ET picks: the FSLE knee or the fallback)

Per-model pooled values are cached in experiments/analysis/et_tolerance_cache.json,
so new runs only evaluate the new models.

Usage (from repo root): .venv/bin/python -m scripts.thesis.make_et_tolerance_table [--write]
"""

import argparse
import glob
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import torch

from scripts.thesis.ftle_error_correlation import DTS, per_sample_errors

EXP = Path("experiments")
CACHE = EXP / "analysis" / "et_tolerance_cache.json"
OUT_JSON = EXP / "analysis" / "et_tolerance_pooled.json"
TABLE = Path("thesis/tables/table_et_tolerance.tex")
EVAL_T = 10
N_BOOT = 2000

# (system, dt tag, tolerance used by ET)
COLUMNS = [
    ("lorenz96", "1", 0.88),
    ("rossler", "1", 0.7),
    ("rossler", "05", 0.7),
    ("lorenz", "05", 0.7),
    ("lorenz", "08", 0.7),
    ("lorenz", "1", 0.7),
]
NAMES = {"lorenz96": "Lorenz-96", "rossler": "Rössler", "lorenz": "Lorenz-63"}
# Table rows: label and the tolerance directory names tried per row, in order.
ROWS = [
    ("0.02--0.03", ["0.02", "0.03"]),
    ("0.05", ["0.05"]),
    ("0.1", ["0.1"]),
    ("0.3", ["0.3"]),
    ("0.5", ["0.5"]),
    ("0.7", ["0.7"]),
    ("0.88", ["0.88"]),
    ("1.0", ["1.0"]),
]


def model_pooled(path, system, dt, cache):
    """MSE at T_val = 1..EVAL_T for one model (cached)."""
    key = str(path)
    if key not in cache:
        e = per_sample_errors(path, system, dt, EVAL_T)[0].mean(axis=0)
        cache[key] = (np.cumsum(e) / np.arange(1, EVAL_T + 1)).tolist()
    return cache[key]


def group(paths, system, dt, cache):
    return np.array([model_pooled(p, system, dt, cache) for p in paths])


def final_eff_T(paths):
    vals = []
    for p in paths:
        meta = torch.load(p, weights_only=False, map_location="cpu")["metadata"]
        eff = meta["adaptive"].get("effective_T_per_epoch")
        if eff:
            vals.append(eff[-1])
    return float(np.median(vals)) if vals else None


def boot_ci(a, b, rng):
    """Seed bootstrap of median(a) / median(b) - 1; a, b: (seeds, T_val)."""
    diffs = [
        np.median(a[rng.integers(0, len(a), len(a))])
        / np.median(b[rng.integers(0, len(b), len(b))])
        - 1
        for _ in range(N_BOOT)
    ]
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def fixed_groups(system, d, dt, cache):
    root = EXP / system / "models" / f"dt_{d}"
    fixed = {}
    for T in range(1, 11):
        paths = sorted(
            glob.glob(str(root / "fixed_200" / "fixed" / f"mlp_T{T}_seed*.pt"))
        )
        if paths:
            fixed[T] = group(paths, system, dt, cache)
    return fixed


def column(system, d, main_tol, cache, rng):
    dt = DTS[d]
    fixed = fixed_groups(system, d, dt, cache)
    T_star = min(fixed, key=lambda T: np.median(fixed[T]))
    ref = fixed[T_star]
    root = EXP / system / "models" / f"dt_{d}"
    tols = {}
    candidates = sorted(
        {Path(p).name[4:] for p in glob.glob(str(root / "error_truncated" / "tol_*"))}
        | {f"{main_tol:g}"},
        key=float,
    )
    for tol in candidates:
        if abs(float(tol) - main_tol) < 1e-9:
            paths, src = (
                sorted(glob.glob(str(root / "et_200" / "adaptive" / "*.pt"))),
                "main",
            )
        else:
            paths, src = (
                sorted(
                    glob.glob(
                        str(
                            root
                            / "error_truncated"
                            / f"tol_{tol}"
                            / "adaptive"
                            / "*.pt"
                        )
                    )
                ),
                "sweep",
            )
        if not paths:
            continue
        g = group(paths, system, dt, cache)
        tols[tol] = {
            "n": len(paths),
            "src": src,
            "rel": float(np.median(g) / np.median(ref) - 1),
            "ci": boot_ci(g, ref, rng),
            "effT": final_eff_T(paths),
        }
        CACHE.write_text(json.dumps(cache))
    return {
        "system": system,
        "dt": dt,
        "best_fixed_T": T_star,
        "main_tol": main_tol,
        "tols": tols,
    }


def half_up(x, digits=0):
    q = Decimal(1).scaleb(-digits)
    return Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP)


def fmt_cell(t, best):
    if t is None:
        return "--"
    sig = t["ci"][0] > 0 or t["ci"][1] < 0
    v = f"{half_up(100 * t['rel']):+}\\%"
    v = f"\\mathbf{{{v}}}" if best else v
    v = f"${v}^{{*}}$" if sig else f"${v}$"
    return f"\\fbox{{{v}}}" if t["n"] >= 20 else v


def write_table(results):
    lines = []
    for label, keys in ROWS:
        cells = []
        for r in results:
            best = min(r["tols"], key=lambda k: r["tols"][k]["rel"])
            k = next((k for k in keys if k in r["tols"]), None)
            cells.append(fmt_cell(r["tols"].get(k) if k else None, k == best))
        lines.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    lines.append("    \\midrule")
    lines.append(
        "    ET tolerance & "
        + " & ".join(
            f"{r['main_tol']:g} (knee)"
            if r["system"] == "lorenz96"
            else f"{r['main_tol']:g}"
            for r in results
        )
        + " \\\\"
    )
    eff = []
    for r in results:
        best = min(r["tols"], key=lambda k: r["tols"][k]["rel"])
        eff.append(f"{half_up(r['tols'][best]['effT'], 1)}")
    lines.append(
        "    $\\bar T_{\\mathrm{ET}}$ at best $\\theta$ & " + " & ".join(eff) + " \\\\"
    )

    tex = TABLE.read_text()
    start = tex.index("\\midrule\n", tex.index("$\\theta$ &")) + len("\\midrule\n")
    end = tex.index("    \\bottomrule")
    TABLE.write_text(tex[:start] + "\n".join(lines) + "\n" + tex[end:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the thesis table")
    args = parser.parse_args()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rng = np.random.default_rng(0)
    results = []
    for system, d, tol in COLUMNS:
        r = column(system, d, tol, cache, rng)
        results.append(r)
        print(
            f"{system} dt={r['dt']} T*={r['best_fixed_T']}: "
            + ", ".join(
                f"{k}:{100 * v['rel']:+.1f}%(n={v['n']})" for k, v in r["tols"].items()
            )
        )
    OUT_JSON.write_text(json.dumps(results, indent=1))
    if args.write:
        write_table(results)
        print(f"wrote {TABLE}")


if __name__ == "__main__":
    main()
