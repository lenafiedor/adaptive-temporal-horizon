"""Thesis figure of ET's measured mean training horizon per epoch (figs/et_horizon.pdf).

Reads `effective_T_per_epoch` from the checkpoints of the 200-epoch ET models; no training.

Usage (from repo root): .venv/bin/python -m scripts.thesis.plot_et_horizon [--root experiments] [--out PATH] [--png PATH]
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib.pyplot as plt
import numpy as np
import torch

from adaptive_horizon.visualization.style import (
    GREEN,
    INK,
    INK_2,
    MUTED,
    SKY,
    TEXT_WIDTH,
    VIOLET,
    apply_rc,
    style_axes,
)

SYSTEMS = [("lorenz", "Lorenz-63"), ("rossler", "Rössler"), ("lorenz96", "Lorenz-96")]
DTS = [("05", "0.05", SKY), ("08", "0.08", VIOLET), ("1", "0.1", GREEN)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "experiments")
    parser.add_argument("--out", default=str(ROOT / "thesis/figs/et_horizon.pdf"))
    parser.add_argument("--png")
    args = parser.parse_args()

    apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.2), sharey=True)
    for ax, (system, name), letter in zip(axes, SYSTEMS, "abc"):
        style_axes(ax)
        for tag, dt, color in DTS:
            files = sorted(
                (
                    args.root / system / "models" / f"dt_{tag}" / "et_200" / "adaptive"
                ).glob("*.pt")
            )
            T = np.array(
                [
                    torch.load(f, map_location="cpu", weights_only=False)["metadata"][
                        "adaptive"
                    ]["effective_T_per_epoch"]
                    for f in files
                ]
            )
            epochs = np.arange(1, T.shape[1] + 1)
            med = np.median(T, axis=0)
            ax.fill_between(
                epochs, T.min(axis=0), T.max(axis=0), color=color, alpha=0.15, lw=0
            )
            ax.plot(epochs, med, color=color, lw=1.4, label=rf"$\Delta t = {dt}$")
            print(
                system,
                dt,
                f"seeds {len(T)}",
                {e: round(med[e - 1], 2) for e in (1, 2, 5, 10, 20, 50, 100, 200)},
                f"final range {T[:, -1].min():.2f}-{T[:, -1].max():.2f}",
            )
        ax.axhline(10, color=MUTED, lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.set_xlim(1, 200)
        ax.set_ylim(0, 10.5)
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.set_title(f"({letter}) {name}", fontsize=8, color=INK, loc="left")
        ax.set_xlabel("epoch", fontsize=7.5, color=INK_2)
    axes[0].set_ylabel(
        r"mean training horizon $\bar T_{\mathrm{ET}}$", fontsize=7.5, color=INK_2
    )
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=170)


if __name__ == "__main__":
    main()
