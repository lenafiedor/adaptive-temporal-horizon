"""NRMSE and SMAPE tables of the thesis (tables/table_{nrmse,smape}.tex).

Each cell gives the median over all (seed, T_val) records and the std over the
per-seed medians. Fixed models are taken at the MSE-selected T* over all T_val.
Only the body of each table is rewritten; its caption and header are kept.

Input: experiments/<system>/evaluation/dt_<d>/*/*mse_results*.json

Usage (from repo root): .venv/bin/python -m scripts.thesis.make_metric_tables [--check]
"""

import argparse
from collections import defaultdict

import numpy as np

from scripts.thesis.make_result_tables import (
    BUDGET,
    DTS,
    EPOCHS_200,
    EXP,
    TABLES,
    load,
)

SYSTEMS = [("rossler", "Rössler"), ("lorenz", "Lorenz-63"), ("lorenz96", "Lorenz-96")]
METRICS = {"nrmse": 100, "smape": 1}  # factor applied to the stored values
TRAIN_TS = range(1, 11)


def values(records, metric, model_type, train_T=None):
    """{seed: [metric at every T_val]}"""
    out = defaultdict(list)
    for r in records:
        if r["model_type"] == model_type and r["train_T"] == train_T:
            out[r["seed"]].append(r[metric])
    return out


def pooled(by_seed):
    return float(np.median(np.concatenate(list(by_seed.values()))))


def regime_cells(system, d, methods, metric):
    records = {key: load(EXP / system, d, folder) for key, folder, _ in methods}
    fixed = records[methods[0][0]]
    t_star = min(TRAIN_TS, key=lambda T: pooled(values(fixed, "mse", "fixed", T)))
    groups = [values(fixed, metric, "fixed", t_star)]
    groups += [values(records[key], metric, "adaptive") for key, _, _ in methods]
    scale = METRICS[metric]
    medians = [f"{scale * pooled(g):.1f}" for g in groups]
    best = min(medians, key=float)
    cells = []
    for median, group in zip(medians, groups):
        std = scale * np.std([np.median(v) for v in group.values()], ddof=1)
        shown = f"\\mathbf{{{median}}}" if median == best else median
        cells.append(f"${shown}^{{\\pm {std:.1f}}}$")
    return cells


def body(metric):
    rows = []
    for i, (system, name) in enumerate(SYSTEMS):
        if i:
            rows.append("    \\midrule")
        for j, (d, dt) in enumerate(DTS):
            cells = regime_cells(system, d, BUDGET, metric)
            cells += regime_cells(system, d, EPOCHS_200, metric)
            label = f"    {name}" if j == 0 else "    "
            rows.append(f"{label} & {dt} & {' & '.join(cells)} \\\\")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="Compare, do not write")
    args = parser.parse_args()
    for metric in METRICS:
        path = TABLES / f"table_{metric}.tex"
        text = path.read_text()
        start = text.index("\\midrule") + len("\\midrule\n")
        new = (
            text[:start] + body(metric) + "\n" + text[text.index("    \\bottomrule") :]
        )
        if args.check:
            print(f"{path}: {'identical' if new == text else 'DIFFERS'}")
        else:
            path.write_text(new)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
