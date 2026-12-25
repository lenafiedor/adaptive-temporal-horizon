"""Optimal fixed horizon T* vs. number of training epochs (epoch sweep).

Reads the evaluations written by run_epoch_sweep.sh
(experiments/<system>/evaluation/epochs_sweep/dt_<d>_<EEE>_epochs/*mse_results*.json)
and, for every epoch budget and scope (T_val = 1, or T_val = 1..10), reports
  - T*: the training horizon with the lowest pooled error (median MSE over all
    (seed, T_val) records, as in make_result_tables.py) and that error,
  - the median and quartiles over seeds of the per-seed optimum (argmin over T of the
    seed's median MSE).
Writes experiments/<system>/evaluation/epochs_sweep/optimal_horizon_summary.csv.

Usage (from repo root): .venv/bin/python -m scripts.thesis.summarize_epoch_sweep [--system lorenz --dt-tag 08]
"""

import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SCOPES = {"T1": [1], "all": list(range(1, 11))}


def load(folder):
    files = sorted(glob.glob(str(folder / "*mse_results*.json")))
    return json.load(open(files[-1]))["evaluation_records"] if files else None


def summarize(records, val_Ts):
    """Pooled T*, its error, and per-seed optimum median and quartiles for one scope."""
    by_T = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["model_type"] == "fixed" and r["val_T"] in val_Ts:
            by_T[r["train_T"]][r["seed"]].append(r["mse"])
    pooled = {
        T: np.median([v for vals in s.values() for v in vals]) for T, s in by_T.items()
    }
    T_star = min(pooled, key=pooled.get)
    seeds = sorted(set.intersection(*(set(s) for s in by_T.values())))
    per_seed = [min(by_T, key=lambda T: np.median(by_T[T][s])) for s in seeds]
    q1, med, q3 = np.percentile(per_seed, [25, 50, 75])
    return {
        "T_star": T_star,
        "mse": float(pooled[T_star]),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "n_seeds": len(seeds),
        "pooled": {int(T): float(v) for T, v in sorted(pooled.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", default="lorenz")
    parser.add_argument("--dt-tag", default="08")
    args = parser.parse_args()
    root = Path("experiments") / args.system / "evaluation" / "epochs_sweep"
    rows = []
    for folder in sorted(root.glob(f"dt_{args.dt_tag}_*_epochs")):
        E = int(re.search(r"_(\d+)_epochs$", folder.name).group(1))
        records = load(folder)
        if records is None:
            print(f"no evaluation in {folder}")
            continue
        row = {"epochs": E}
        for scope, val_Ts in SCOPES.items():
            s = summarize(records, val_Ts)
            row["n_seeds"] = s["n_seeds"]
            row[f"T_star_{scope}"] = s["T_star"]
            row[f"mse_{scope}"] = f"{s['mse']:.6g}"
            row[f"{scope}_seed_q1"] = s["q1"]
            row[f"{scope}_seed_median"] = s["median"]
            row[f"{scope}_seed_q3"] = s["q3"]
            row[f"pooled_{scope}"] = json.dumps(s["pooled"])
        rows.append(row)
    rows.sort(key=lambda r: r["epochs"])
    out = root / "optimal_horizon_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"E={r['epochs']:4d}  T*_1={r['T_star_T1']} ({r['T1_seed_q1']:g}-{r['T1_seed_q3']:g}) "
            f"mse {r['mse_T1']}  T*_all={r['T_star_all']} ({r['all_seed_q1']:g}-{r['all_seed_q3']:g}) "
            f"mse {r['mse_all']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
