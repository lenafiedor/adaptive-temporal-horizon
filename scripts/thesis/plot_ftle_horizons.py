"""Sanity check of the FTLE -> horizon mapping on the actual training trajectory.

Builds the LM training dataset (`LyapunovBasedDataset`, train split) exactly as
training does, then colors a stretch of its trajectory by
  1. the local Lyapunov exponent lambda_1^loc (same quantity as lorenz_lle_heatmap),
  2. the forward FTLE score over base_T steps used by the dataset,
  3. the horizon T assigned to each sample.
A second figure compares the three quantities directly (rank correlations,
lambda_1^loc distribution per assigned T).

Usage (from repo root): .venv/bin/python -m scripts.thesis.plot_ftle_horizons --system lorenz --dt 0.08
Thesis figure: ... --system lorenz --dt 0.08 --spread 1 --copy-to thesis/figs
"""

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from adaptive_horizon import config
from adaptive_horizon.data.adaptive_dataset import LyapunovBasedDataset
from adaptive_horizon.dynamics.integrators import (
    resolve_integration_substeps,
    rk4_step,
)
from adaptive_horizon.dynamics.lyapunov import compute_local_lyapunov
from adaptive_horizon.visualization.style import (
    GRID,
    HORIZON_RAMP,
    INK,
    INK_2,
    NEUTRAL,
    RED,
    RED_RAMP,
    VIOLET,
    VIOLET_RAMP,
    apply_rc,
    style_axes,
    style_axes_3d,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "thesis_results"
QR_WARMUP = 500  # steps discarded so the QR frame aligns with the Lyapunov vectors


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def colorbar(fig, points, ax, ticks=None):
    cbar = fig.colorbar(
        points, ax=ax, location="bottom", shrink=0.7, aspect=25, pad=0.02
    )
    if ticks is not None:
        cbar.set_ticks(ticks)
    else:
        cbar.locator = matplotlib.ticker.MaxNLocator(nbins=4)
        cbar.update_ticks()
    cbar.ax.tick_params(labelsize=6, colors=INK_2, length=0)
    cbar.outline.set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default=config.DEFAULT_SYSTEM)
    parser.add_argument("--dt", type=float, default=config.DT)
    parser.add_argument(
        "--time",
        type=float,
        default=500.0,
        help="Length of the plotted trajectory stretch in time units",
    )
    parser.add_argument(
        "--line-time",
        type=float,
        default=40.0,
        help="Time units of trajectory drawn as a colored line",
    )
    parser.add_argument(
        "--spread",
        type=int,
        default=None,
        help=f"T ranges over base_T +- spread (default {config.SPREAD})",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Also copy the attractor heatmap to DIR/<system>_ftle_horizon_heatmap.pdf",
    )
    args = parser.parse_args()

    apply_rc()
    (OUT / "preview").mkdir(parents=True, exist_ok=True)

    ds = LyapunovBasedDataset(
        system=args.system, dt=args.dt, split="train", spread=args.spread
    )
    traj = ds.raw_trajectory.numpy()
    ftle = ds.scores[0]
    horizons = ds.horizons[0]
    print(
        f"{ds.system.label} dt={args.dt}: lambda_est={ds.lambda_estimate:.4f}, "
        f"base_T={ds.base_T}, T range [{ds.min_T}, {ds.max_T}], "
        f"counts={ds.horizon_counts()}"
    )

    n = min(round(args.time / args.dt), len(ftle) - QR_WARMUP)
    lles = compute_local_lyapunov(
        traj[: QR_WARMUP + n + ds.base_T + 1],
        dt=args.dt,
        system=ds.system,
        integration_dt=config.INTEGRATION_DT,
    )[:, 0]
    lle_window = np.convolve(lles, np.ones(ds.base_T) / ds.base_T, mode="valid")
    sl = slice(QR_WARMUP, QR_WARMUP + n)
    points, lle, score, T = traj[sl], lles[sl], ftle[sl], horizons[sl]
    lle_win = lle_window[sl]

    rho_inst = spearman(lle, score)
    rho_lle_ftle = spearman(lle_win, score)
    rho_lle_T = spearman(lle_win, T)
    rho_ftle_T = spearman(score, T)
    print(
        f"Spearman: inst. lle~ftle={rho_inst:.3f}, window lle~ftle="
        f"{rho_lle_ftle:.3f}, window lle~T={rho_lle_T:.3f}, ftle~T={rho_ftle_T:.3f}"
    )

    tag = f"{ds.system.name}_dt{str(args.dt).split('.')[-1]}_spread{ds.spread}"
    div = LinearSegmentedColormap.from_list("div", [VIOLET, NEUTRAL, RED])

    fig = plt.figure(figsize=(6.3, 2.3), constrained_layout=True)
    T_values = np.arange(ds.min_T, ds.max_T + 1)
    T_ramp = HORIZON_RAMP
    T_cmap = matplotlib.colors.ListedColormap(
        T_ramp(np.linspace(0, 1, len(T_values))) if len(T_values) > 1 else [VIOLET]
    )
    ftle_cmap = RED_RAMP
    T_norm = matplotlib.colors.BoundaryNorm(
        np.append(T_values, T_values[-1] + 1) - 0.5, T_cmap.N
    )
    panels = [
        ("(a) $\\lambda^{\\mathrm{loc}}_1$", lle, None, div, None),
        (f"(b) FTLE $\\Lambda_m$ ($W={ds.base_T}$)", score, None, ftle_cmap, None),
        ("(c) assigned $T_m$", T, T_norm, T_cmap, T_values),
    ]
    for i, (title, values, norm, cmap, ticks) in enumerate(panels):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        if norm is None:
            lo, hi = np.percentile(values, [1, 99])
            if lo < 0 < hi:
                norm = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
            else:
                norm = matplotlib.colors.Normalize(vmin=lo, vmax=hi)
        sc = ax.scatter(
            *points[:, :3].T,
            c=values,
            cmap=cmap,
            norm=norm,
            s=0.6,
            linewidths=0,
            rasterized=True,
        )
        ax.view_init(elev=20, azim=-60)
        ax.set_box_aspect(None, zoom=0.88)
        style_axes_3d(ax)
        ax.set_title(title, fontsize=8, color=INK, y=0.92)
        colorbar(fig, sc, ax, ticks)
    fig.savefig(OUT / f"{tag}_ftle_horizon_heatmap.pdf", dpi=300)
    fig.savefig(OUT / "preview" / f"{tag}_ftle_horizon_heatmap.png", dpi=150)
    if args.copy_to is not None:
        target = args.copy_to / f"{ds.system.name}_ftle_horizon_heatmap.pdf"
        shutil.copy(OUT / f"{tag}_ftle_horizon_heatmap.pdf", target)
        print(f"Copied heatmap to {target}")
    plt.close(fig)

    # --- Figure 1b: the trajectory itself, colored segment by segment ---
    # Each sampled interval [i, i+1] is refined with the data integrator, so the
    # curve passes exactly through the training samples and is colored by the
    # FTLE / horizon of the sample it starts from. A faint gray copy of the
    # longer stretch shows the attractor underneath.
    substeps = resolve_integration_substeps(args.dt, config.INTEGRATION_DT)
    m = min(round(args.line_time / args.dt), n)
    fine, owner = [], []
    for i in range(m):
        x = points[i, :3].astype(float)
        fine.append(x)
        owner.append(i)
        for _ in range(substeps - 1):
            x = rk4_step(ds.system.rhs, x, config.INTEGRATION_DT)
            fine.append(x)
            owner.append(i)
    fine.append(points[m, :3])
    fine, owner = np.array(fine), np.array(owner)
    segments = np.stack([fine[:-1], fine[1:]], axis=1)

    fig = plt.figure(figsize=(6.3, 3.0), constrained_layout=True)
    line_panels = [
        (f"FTLE $\\Lambda_m$ ($W={ds.base_T}$)", score, ftle_cmap, None, None),
        ("assigned $T_m$", T, T_cmap, T_norm, T_values),
    ]
    for i, (title, values, cmap, norm, ticks) in enumerate(line_panels):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        if norm is None:
            norm = matplotlib.colors.Normalize(*np.percentile(values, [1, 99]))
        ax.plot(*points[:, :3].T, color=GRID, linewidth=0.15, alpha=0.6, zorder=0)
        lc = Line3DCollection(
            segments, cmap=cmap, norm=norm, linewidths=0.9, capstyle="round"
        )
        lc.set_array(values[owner])
        ax.add_collection3d(lc)
        ax.view_init(elev=20, azim=-60)
        ax.set_box_aspect(None, zoom=0.9)
        style_axes_3d(ax)
        ax.set_title(title, fontsize=8, color=INK, y=0.95)
        colorbar(fig, lc, ax, ticks)
    fig.suptitle(
        f"{ds.system.label} training trajectory, $\\Delta t={args.dt}$, "
        f"spread {ds.spread} (colored: first {m * args.dt:g} time units)",
        fontsize=8,
        color=INK_2,
    )
    fig.savefig(OUT / f"{tag}_ftle_horizon_trajectory.pdf", dpi=300)
    fig.savefig(OUT / "preview" / f"{tag}_ftle_horizon_trajectory.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: direct comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1), constrained_layout=True)
    ax = axes[0]
    win_label = f"$\\langle\\lambda^{{\\mathrm{{loc}}}}_1\\rangle_{{{ds.base_T}}}$"
    ax.hexbin(lle_win, score, gridsize=40, bins="log", cmap=VIOLET_RAMP, linewidths=0)
    ax.set_xlabel(win_label, fontsize=8, color=INK_2)
    ax.set_ylabel("FTLE", fontsize=8, color=INK_2)
    ax.set_title(f"$\\rho_s={rho_lle_ftle:.2f}$", fontsize=8, color=INK)

    for ax, values, label, rho in (
        (axes[1], lle_win, win_label, rho_lle_T),
        (axes[2], score, "FTLE", rho_ftle_T),
    ):
        groups = [values[T == t] for t in T_values]
        keep = [k for k, g in enumerate(groups) if len(g)]
        bp = ax.boxplot(
            [groups[k] for k in keep],
            positions=T_values[keep],
            widths=0.6,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": RED, "linewidth": 1.2},
        )
        for patch in bp["boxes"]:
            patch.set(facecolor=VIOLET, alpha=0.6, linewidth=0.5)
        for k in keep:
            ax.text(
                T_values[k],
                1.0,
                f"{len(groups[k]) / len(values):.0%}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=6,
                color=INK_2,
            )
        ax.set_xlabel("assigned $T$", fontsize=8, color=INK_2)
        ax.set_ylabel(label, fontsize=8, color=INK_2)
        ax.set_title(f"$\\rho_s={rho:.2f}$", fontsize=8, color=INK, pad=10)
    for ax in axes:
        style_axes(ax)
    fig.savefig(OUT / f"{tag}_ftle_horizon_scatter.pdf", dpi=300)
    fig.savefig(OUT / "preview" / f"{tag}_ftle_horizon_scatter.png", dpi=150)
    plt.close(fig)

    mu, sigma = float(np.mean(ftle)), float(np.std(ftle))
    half_range = max(1.0, (ds.max_T - ds.min_T) / 2.0)
    edges = [mu + sigma * (ds.base_T - (t + 0.5)) / half_range for t in T_values[:-1]]
    bins = np.linspace(*np.percentile(ftle, [0, 99.9]), 80)
    fig, (ax, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.3),
        gridspec_kw={"width_ratios": [2.6, 1]},
        constrained_layout=True,
    )
    ax.hist(
        [ftle[horizons == t] for t in T_values],
        bins=bins,
        stacked=True,
        color=[T_cmap(k) for k in range(len(T_values))],
        linewidth=0,
        density=True,
    )
    for edge in edges:
        ax.axvline(edge, color=INK_2, linewidth=0.6, linestyle=":")
    ax.axvline(mu, color=RED, linewidth=1.0)
    ax.text(
        mu,
        1.0,
        " mean",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=6,
        color=RED,
    )
    ax.set_xlabel(f"FTLE $\\Lambda_m$ ($W={ds.base_T}$)", fontsize=8, color=INK_2)
    ax.set_ylabel("Density", fontsize=8, color=INK_2)
    ax.set_title(
        f"{ds.system.label}, $\\Delta t={args.dt}$, spread {ds.spread}: "
        f"mean {mu:.2f}, std {sigma:.2f}",
        fontsize=8,
        color=INK,
    )

    shares = np.array([np.mean(horizons == t) for t in T_values])
    ax_bar.bar(
        T_values,
        shares,
        color=[T_cmap(k) for k in range(len(T_values))],
        width=0.75,
    )
    for t, s in zip(T_values, shares):
        ax_bar.text(t, s, f"{s:.0%}", ha="center", va="bottom", fontsize=6, color=INK_2)
    ax_bar.set_xticks(T_values)
    ax_bar.set_xlabel("assigned $T$", fontsize=8, color=INK_2)
    ax_bar.set_ylabel("Share of samples", fontsize=8, color=INK_2)
    ax_bar.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax_bar.set_ylim(0, shares.max() * 1.18)
    for a in (ax, ax_bar):
        style_axes(a)
    fig.savefig(OUT / f"{tag}_ftle_distribution.pdf", dpi=300)
    fig.savefig(OUT / "preview" / f"{tag}_ftle_distribution.png", dpi=150)
    plt.close(fig)
    print(
        f"FTLE mean={mu:.3f} std={sigma:.3f} skew="
        f"{float(np.mean(((ftle - mu) / sigma) ** 3)):.2f}; T bin edges: "
        + ", ".join(f"{e:.2f}" for e in edges)
    )
    print(
        f"Wrote {tag}_ftle_{{horizon_heatmap,horizon_trajectory,horizon_scatter,distribution}}.pdf to {OUT}"
    )


if __name__ == "__main__":
    main()
