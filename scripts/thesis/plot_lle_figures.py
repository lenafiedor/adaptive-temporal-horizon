"""Thesis figures of the local Lyapunov exponents (LLEs) on an attractor.

  <system>_lle_histogram.pdf  distribution of lambda_i^loc (log density) with its mean
  <system>_lle_heatmap.pdf    attractor colored by each lambda_i^loc

The trajectory and LLEs are computed as in
`python -m adaptive_horizon.analysis.compute_lyapunov --mode local` (same seed
and burn-in), with dt = 0.01 and 50 000 steps as stated in the thesis captions.
Colors come from the thesis style.

Usage (from repo root): .venv/bin/python -m scripts.thesis.plot_lle_figures [--system lorenz] [--out thesis/figs]
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from adaptive_horizon import config
from adaptive_horizon.config import resolve_burn_in_steps
from adaptive_horizon.data.utils import simulate_trajectory
from adaptive_horizon.dynamics.lyapunov import compute_local_lyapunov
from adaptive_horizon.dynamics.systems import get_system
from adaptive_horizon.visualization.style import (
    INK,
    INK_2,
    NEUTRAL,
    RED,
    TEXT_WIDTH,
    VIOLET,
    apply_rc,
    style_axes,
    style_axes_3d,
)

DIVERGING = LinearSegmentedColormap.from_list("violet_red", [VIOLET, NEUTRAL, RED])


def local_exponents(system, dt, steps):
    burn_in = resolve_burn_in_steps(dt)
    rng = np.random.default_rng(config.RANDOM_SEED)
    traj = np.array(
        simulate_trajectory(
            system,
            initial_state=system.sample_initial_state(rng),
            dt=dt,
            steps=steps,
            burn_in=burn_in,
        )
    )
    lles = compute_local_lyapunov(traj, dt=dt, system=system)
    return traj[: len(lles)], lles


def label(i):
    return rf"$\lambda^{{\mathrm{{loc}}}}_{i + 1}$"


def histogram(lles, out):
    n = lles.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(TEXT_WIDTH, 2.0))
    for i, ax in enumerate(np.atleast_1d(axes)):
        style_axes(ax)
        v = lles[:, i]
        ax.hist(v, bins=50, density=True, color=VIOLET, alpha=0.85, linewidth=0)
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        mean = float(np.mean(v))
        mean = 0.0 if abs(mean) < 5e-4 else mean  # no "-0.000"
        ax.axvline(mean, color=RED, lw=1.2)
        ax.text(
            0.97,
            0.95,
            f"mean = {mean:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            color=INK_2,
        )
        ax.set_xlabel(label(i), fontsize=8, color=INK_2)
    np.atleast_1d(axes)[0].set_ylabel("Density", fontsize=7.5, color=INK_2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def heatmap(traj, lles, out):
    n = lles.shape[1]
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.4), constrained_layout=True)
    for i in range(n):
        v = lles[:, i]
        lo, hi = np.percentile(v, [1, 99])
        center = 0.0 if lo < 0 < hi else float(np.mean(v))
        norm = (
            TwoSlopeNorm(vcenter=center, vmin=lo, vmax=hi)
            if lo < center < hi
            else Normalize(lo, hi)
        )
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        sc = ax.scatter(
            *traj[:, :3].T,
            c=v,
            cmap=DIVERGING,
            norm=norm,
            s=0.4,
            linewidths=0,
            rasterized=True,
        )
        ax.view_init(elev=20, azim=-60)
        ax.set_box_aspect(None, zoom=0.88)
        style_axes_3d(ax)
        ax.set_title(label(i), fontsize=8, color=INK, y=0.92)
        cbar = fig.colorbar(
            sc, ax=ax, location="bottom", shrink=0.7, aspect=25, pad=0.02
        )
        cbar.locator = mticker.MaxNLocator(nbins=4)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=6, colors=INK_2, length=0)
        cbar.outline.set_visible(False)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", default="lorenz")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--out", type=Path, default=ROOT / "thesis" / "figs")
    args = parser.parse_args()
    apply_rc()
    system = get_system(args.system)
    traj, lles = local_exponents(system, args.dt, args.steps)
    print(
        f"{system.label}: mean LLEs " + ", ".join(f"{m:.3f}" for m in lles.mean(axis=0))
    )
    histogram(lles, args.out / f"{system.name}_lle_histogram.pdf")
    heatmap(traj, lles, args.out / f"{system.name}_lle_heatmap.pdf")
    print(f"wrote {args.out}/{system.name}_lle_{{histogram,heatmap}}.pdf")


if __name__ == "__main__":
    main()
