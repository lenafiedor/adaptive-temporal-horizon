"""Thesis figure of the sensitivity to the Lyapunov fraction (figs/gamma_sensitivity.pdf).

For every gamma, the base horizon T_base = clip(round(gamma / (lambda * dt)), 1, 10)
is computed per configuration, and the median MSE of the fixed-horizon model trained
at T_base is divided by that of the best fixed horizon. Shown for the six Lorenz
configurations; Rössler is clipped to T_max over most of the range.

No model is trained: fixed-horizon models at T_base stand in for LM.

Input: scripts/thesis/data/numbers.json

Usage (from repo root): .venv/bin/python -m scripts.thesis.plot_gamma_sensitivity [--out thesis/figs/gamma_sensitivity.pdf] [--png PATH]
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from adaptive_horizon.config import LYAPUNOV_FRACTION, MAX_TRAIN_T
from adaptive_horizon.dynamics.lyapunov import lyapunov_center_horizon
from adaptive_horizon.visualization.style import (
    GREEN,
    INK,
    INK_2,
    MUTED,
    TEXT_WIDTH,
    VIOLET,
    apply_rc,
    style_axes,
)

NUMBERS = json.loads((ROOT / "scripts/thesis/data/numbers.json").read_text())
DTS = {"dt05": 0.05, "dt08": 0.08, "dt1": 0.1}
CONFIGS = [f"{s}_{d}" for s in ("lorenz", "lorenz96") for d in DTS]
GAMMAS = np.arange(10, 101) / 100
SCOPES = [
    ("T1", r"(a) one-step error ($T_{\mathrm{val}} = 1$)"),
    ("all", r"(b) pooled error ($T_{\mathrm{val}} = 1$–$10$)"),
]
REGIMES = [("20", VIOLET), ("200", GREEN)]


def excess(config, scope, epochs, gamma):
    entry = NUMBERS[config]
    curve = {int(T): mse for T, mse in entry[scope][f"curve_{epochs}"].items()}
    dt = DTS[config.split("_")[1]]
    T = lyapunov_center_horizon(
        entry["meta"]["lambda_estimate"], dt, gamma, MAX_TRAIN_T
    )
    return curve[T] / min(curve.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default=str(ROOT / "thesis/figs/gamma_sensitivity.pdf")
    )
    parser.add_argument("--png")
    args = parser.parse_args()

    apply_rc()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5), sharey=True)
    for ax, (scope, title) in zip(axes, SCOPES):
        style_axes(ax)
        for epochs, color in REGIMES:
            r = np.array(
                [[excess(c, scope, epochs, g) for g in GAMMAS] for c in CONFIGS]
            )
            mean = np.exp(np.log(r).mean(axis=0))
            ax.fill_between(
                GAMMAS, r.min(axis=0), r.max(axis=0), color=color, alpha=0.13, lw=0
            )
            ax.plot(GAMMAS, mean, color=color, lw=1.6, label=f"{epochs} epochs")
            i = int(np.flatnonzero(np.isclose(GAMMAS, LYAPUNOV_FRACTION))[0])
            ok = GAMMAS[mean <= 1.15]
            print(
                f"{scope:>3} {epochs:>3} ep: gamma={LYAPUNOV_FRACTION}: mean {mean[i]:.3f}, max {r[:, i].max():.3f} | "
                f"best {mean.min():.3f} at {GAMMAS[np.isclose(mean, mean.min())]} | <=1.15 at {ok.min()}-{ok.max()} "
                f"(contiguous: {len(ok) == round((ok.max() - ok.min()) * 100) + 1}) | "
                + ", ".join(
                    f"{g}: {mean[round(g * 100) - 10]:.2f}"
                    for g in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
                )
            )
        ax.axvline(LYAPUNOV_FRACTION, color=MUTED, ls="--", lw=0.9)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.FixedLocator([1, 1.5, 2, 3, 5, 10]))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlim(GAMMAS[0], GAMMAS[-1])
        ax.set_ylim(0.95, 13)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel(r"Lyapunov fraction $\gamma$", fontsize=7.5, color=INK_2)
    axes[0].set_ylabel(r"MSE relative to $T^*$", fontsize=7.5, color=INK_2)
    axes[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=170)


if __name__ == "__main__":
    main()
