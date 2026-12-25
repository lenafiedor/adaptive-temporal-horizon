"""Thesis figure of the epoch sweep (figs/epoch_sweep.pdf).

Optimal fixed horizon vs. number of training epochs, for T_val = 1 and for all
T_val: median (line) and IQR (shaded) of the per-seed optima.

Input: experiments/<system>/evaluation/epochs_sweep/optimal_horizon_summary.csv
(written by summarize_epoch_sweep.py).

Usage (from repo root): .venv/bin/python -m scripts.thesis.plot_epoch_sweep [--out thesis/figs/epoch_sweep.pdf] [--png]
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from adaptive_horizon.visualization.style import (
    GREEN,
    INK_2,
    TEXT_WIDTH,
    VIOLET,
    apply_rc,
    style_axes,
)

LABEL_KW = {"fontsize": 7.5, "color": INK_2}
SUMMARY = (
    ROOT
    / "experiments"
    / "lorenz"
    / "evaluation"
    / "epochs_sweep"
    / "optimal_horizon_summary.csv"
)
SCOPES = [
    ("T1", VIOLET, r"$T_{\mathrm{val}} = 1$"),
    ("all", GREEN, r"$T_{\mathrm{val}} = 1$–$10$"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=str(ROOT / "thesis" / "figs" / "epoch_sweep.pdf")
    )
    parser.add_argument(
        "--png", action="store_true", help="also write a PNG preview next to the PDF"
    )
    args = parser.parse_args()
    rows = list(csv.DictReader(SUMMARY.read_text().splitlines()))
    E = [int(r["epochs"]) for r in rows]

    apply_rc()
    fig, ax = plt.subplots(figsize=(0.62 * TEXT_WIDTH, 2.3))
    style_axes(ax)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(mticker.FixedLocator([1, 2, 4, 8, 16, 32, 64, 128]))
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.85, 128 * 1.15)
    ax.set_ylim(0.5, 8.5)
    ax.set_yticks(range(1, 9))
    ax.set_xlabel("Training epochs", **LABEL_KW)
    ax.set_ylabel("Optimal fixed horizon", **LABEL_KW)

    for scope, color, label in SCOPES:
        lo = [float(r[f"{scope}_seed_q1"]) for r in rows]
        hi = [float(r[f"{scope}_seed_q3"]) for r in rows]
        y = [float(r[f"{scope}_seed_median"]) for r in rows]
        ax.fill_between(E, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(
            E,
            y,
            color=color,
            lw=1.4,
            marker="o",
            ms=3.5,
            mec="white",
            mew=0.6,
            zorder=3,
        )
        ax.annotate(
            label,
            (E[-1], y[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            color=INK_2,
            annotation_clip=False,
        )

    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, bbox_inches="tight")
    if args.png:
        fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
