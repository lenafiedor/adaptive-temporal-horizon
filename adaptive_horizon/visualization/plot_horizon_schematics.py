"""Schematic figures of how the training horizon evolves in each adaptive method.

The curves are illustrative, not measured: losses, FTLEs, and forecast errors
are synthetic. Wherever the horizon logic exists in code, the schematics use it:
``HorizonScheduler`` for LS/VS, ``mean_horizon`` for LM/LMR, the WL weight
formula with the configured parameters, and the ET truncation rule.

Writes ``horizon_schematic_*.pdf`` to ``thesis/figs`` by default.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from adaptive_horizon import config
from adaptive_horizon.dynamics.lyapunov import mean_horizon
from adaptive_horizon.training.schedules import HorizonScheduler
from adaptive_horizon.visualization.plotting import save_figure
from adaptive_horizon.visualization.style import (
    GREEN,
    GRID,
    INK,
    INK_2,
    LIGHT_VIOLET,
    MUTED,
    RED,
    TEXT_WIDTH,
    VIOLET,
    VIOLET_RAMP,
    apply_rc,
    style_axes,
)

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "thesis" / "figs"

EPOCHS = 200
T_MAX = config.MAX_TRAIN_T
T_BASE = 5  # schematic Lyapunov-based center horizon
DT = config.DT
LABEL = 7
SMALL = 6


# --------------------------------------------------------------------------- #
# Synthetic horizon trajectories
# --------------------------------------------------------------------------- #
def ls_horizon():
    """Linear scheduler: T grows by one every EPOCHS // T_MAX epochs."""
    sched = HorizonScheduler.fixed(T_MAX, EPOCHS)
    T = []
    for _ in range(EPOCHS):
        T.append(sched.T)
        sched.step()
    return np.array(T)


def vs_val_score(T, s, start):
    """Synthetic smoothed T_val=10 validation score in stage ``T``.

    The stage floor is U-shaped in T (too-short rollouts generalize poorly,
    too-long ones destabilize training); within a stage the score decays
    from ``start`` towards it.
    """
    floor = 0.10 + 0.012 * (T - 6) ** 2 + 0.05 * max(0, T - 7) ** 1.6
    return floor + (start - floor) * np.exp(-s / 4.0)


def vs_horizon(seed=3):
    """Validation search: stall-triggered curriculum, then the selected T."""
    rng = np.random.default_rng(seed)
    sched = HorizonScheduler.stall(T_MAX)
    T_hist, scores, candidates = [], [], []
    stage_epoch, start = 0, 0.9
    selected_T: int | None = None
    for epoch in range(EPOCHS):
        if selected_T is not None:
            T_hist.append(selected_T)
            scores.append(np.nan)
            continue
        T = sched.T
        T_hist.append(T)
        score = vs_val_score(T, stage_epoch, start) * (1 + 0.01 * rng.normal())
        scores.append(score)
        stage_epoch += 1
        if sched.step(score):
            candidates.append((epoch + 1, T, sched.stage_score))
            if T == T_MAX:
                best = min(c[2] for c in candidates)
                selected_T = max(
                    (c for c in candidates if c[2] <= best), key=lambda c: c[1]
                )[1]
            else:
                # New, longer rollouts are harder: the score jumps up a little.
                start = score * 1.15 + 0.02
                stage_epoch = 0
    return np.array(T_hist), np.array(scores), candidates, selected_T


def ftle_series(n=240, seed=1):
    """Smooth, positive, intermittent FTLE-like signal along a trajectory."""
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    base = 0.9 + 0.5 * np.sin(2 * np.pi * x / 70) + 0.3 * np.sin(2 * np.pi * x / 23)
    bursts = np.zeros(n)
    for c in rng.choice(n, 5, replace=False):
        bursts += 1.6 * np.exp(-0.5 * ((x - c) / 4.0) ** 2)
    noise = np.convolve(rng.normal(0, 0.25, size=n), np.full(5, 0.2), mode="same")
    return np.clip(base + bursts + noise, 0.05, None)


# Local FTLEs over a few model steps are several times the global MLE.
WL_FTLE_SCALE = 3.0


def lm_horizons(ftle):
    T_l = max(1, T_BASE - config.SPREAD)
    T_h = min(T_BASE + config.SPREAD, T_MAX)
    return mean_horizon(ftle, T_BASE, T_l, T_h), T_l, T_h


def wl_weights(ftle, T=T_BASE, dt=DT):
    """Unnormalized WL step weights (before the per-sample normalization)."""
    taus = np.arange(1, T + 1)
    budget = np.clip(np.asarray(ftle), 0, None)[:, None] * taus[None, :] * dt
    w = 1 / (1 + np.exp(-(config.RHO - budget) / config.TEMPERATURE))
    return np.maximum(w, config.WEIGHT_FLOOR)


def et_error(j, e1, growth):
    """Logistic error growth from one-step error ``e1`` to saturation sqrt(2)."""
    sat = np.sqrt(2)
    return sat / (1 + (sat / e1 - 1) * np.exp(-growth * (j - 1)))


def et_truncation(errors, tol):
    """First step whose error exceeds ``tol`` (inclusive), else T_MAX."""
    over = errors > tol
    return np.where(over.any(axis=-1), over.argmax(axis=-1) + 1, errors.shape[-1])


ET_TOL = config.FSLE_FALLBACK_TOLERANCE


def et_one_step_error(epoch):
    return 0.015 + 0.35 * np.exp(-np.asarray(epoch) / 18.0)


def et_horizon(n_samples=2000, epochs=110, seed=0):
    """Per-epoch distribution of t*_m under shrinking one-step error."""
    rng = np.random.default_rng(seed)
    growth = rng.lognormal(np.log(0.55), 0.35, n_samples)  # local instability
    j = np.arange(1, T_MAX + 1)
    stats = []
    for epoch in range(epochs):
        e1 = et_one_step_error(epoch) * rng.lognormal(0, 0.2, n_samples)
        t_star = et_truncation(et_error(j[None], e1[:, None], growth[:, None]), ET_TOL)
        stats.append((t_star.mean(), *np.percentile(t_star, [10, 90])))
    return np.array(stats)


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def horizon_axes(ax, title, xmax=EPOCHS, ylabel=True):
    style_axes(ax)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, T_MAX + 1)
    ax.set_yticks([1, T_BASE, T_MAX])
    ax.set_xlabel("epoch", fontsize=LABEL, color=INK_2)
    if ylabel:
        ax.set_ylabel("training horizon $T$", fontsize=LABEL, color=INK_2)
    ax.set_title(title, fontsize=LABEL + 1, color=INK, loc="left")


def draw_ls(ax, ylabel=True):
    T = ls_horizon()
    ax.step(np.arange(EPOCHS + 1), np.r_[T, T[-1]], where="post", color=VIOLET, lw=1.4)
    ax.axhline(T_MAX, color=MUTED, lw=0.7, ls="--")
    ax.text(4, T_MAX + 0.25, "$T_{\\max}$", fontsize=SMALL, color=MUTED)
    horizon_axes(ax, "(a) Linear scheduler (LS)", ylabel=ylabel)


def draw_vs(ax, vs, ylabel=True, annotate=True):
    T, _, cands, sel = vs
    end = cands[-1][0]
    x = np.arange(EPOCHS + 1)
    Tp = np.r_[T, T[-1]].astype(float)
    ax.step(x[: end + 1], Tp[: end + 1], where="post", color=VIOLET, lw=1.4)
    ax.step(x[end:], Tp[end:], where="post", color=GREEN, lw=1.6)
    ax.plot([end, end], [T_MAX, sel], color=GREEN, lw=0.9, ls=":")
    for ep, t, _ in cands:
        is_sel = t == sel
        ax.plot(
            ep,
            t,
            "o",
            ms=4.5 if is_sel else 2.8,
            mfc=GREEN if is_sel else "white",
            mec=GREEN if is_sel else VIOLET,
            mew=0.9,
            zorder=3,
        )
    if annotate:
        ax.axvspan(0, end, color=GRID, alpha=0.35, lw=0)
        ax.text(end / 2, 0.35, "curriculum", fontsize=SMALL, color=INK_2, ha="center")
        ax.text(
            (end + EPOCHS) / 2,
            0.35,
            "train at $T_{\\mathrm{VS}}$",
            fontsize=SMALL,
            color=GREEN,
            ha="center",
        )
    ax.text(
        end + 3, sel + 0.4, f"$T_{{\\mathrm{{VS}}}}={sel}$", fontsize=SMALL, color=GREEN
    )
    horizon_axes(ax, "(b) Validation search (VS)", ylabel=ylabel)


def draw_lm(ax, ylabel=True):
    T_l = max(1, T_BASE - config.SPREAD)
    T_h = min(T_BASE + config.SPREAD, T_MAX)
    ax.axhspan(T_l, T_h, color=VIOLET, alpha=0.15, lw=0)
    ax.axhline(T_BASE, color=VIOLET, lw=1.4)
    ax.text(6, T_h + 0.35, "per-sample $T_m$", fontsize=SMALL, color=VIOLET)
    horizon_axes(ax, "(c) Lyapunov-mean (LM/LMR)", ylabel=ylabel)
    ax.set_yticks([1, T_BASE, T_MAX])
    ax.set_yticklabels(["1", "$T_{\\mathrm{base}}$", str(T_MAX)])


def draw_wl(ax, ylabel=True):
    """All samples roll out T_base steps; shading shows the mean step weight.

    Step j is drawn as the band (j - 1, j], so the shading ends at T_base.
    """
    ftle = WL_FTLE_SCALE * ftle_series(4000, seed=7)
    w = wl_weights(ftle).mean(axis=0)
    for j, wj in enumerate(w, start=1):
        ax.axhspan(
            j - 1,
            j,
            color=VIOLET,
            alpha=0.1 + 0.75 * (wj - w.min()) / (w.max() - w.min()),
            lw=0,
        )
    horizon_axes(ax, "(d) FTLE-weighted loss (WL)", ylabel=ylabel)
    ax.set_yticks([1, T_BASE, T_MAX])
    ax.set_yticklabels(["1", "$T_{\\mathrm{base}}$", str(T_MAX)])


def annotate_wl(ax):
    """Arrow along the rollout: later steps get smaller weights."""
    x = EPOCHS * 0.5
    ax.annotate(
        "",
        xy=(x, T_BASE - 0.2),
        xytext=(x, 0.2),
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.9},
    )
    ax.text(
        x + 6,
        T_BASE + 0.4,
        "later steps: smaller weight",
        fontsize=SMALL,
        color=INK,
        ha="center",
    )


def draw_et(ax, et, ylabel=True):
    ep = np.arange(len(et))
    ax.fill_between(ep, et[:, 1], et[:, 2], color=VIOLET, alpha=0.15, lw=0, step="mid")
    ax.plot(ep, et[:, 0], color=VIOLET, lw=1.4)
    ax.axhline(T_MAX, color=MUTED, lw=0.7, ls="--")
    ax.text(4, T_MAX + 0.25, "rollout cap $T_{\\max}$", fontsize=SMALL, color=MUTED)
    ax.text(
        len(et) * 0.97,
        1.6,
        "mean $\\bar T_{\\mathrm{ET}}$\n(band: 10–90% of samples)",
        fontsize=SMALL,
        color=INK_2,
        ha="right",
    )
    horizon_axes(ax, "(e) Error truncation (ET)", xmax=len(et), ylabel=ylabel)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_overview(vs, et):
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.3))
    gs = GridSpec(2, 6, figure=fig, hspace=0.62, wspace=0.9)
    draw_ls(fig.add_subplot(gs[0, 0:2]))
    draw_vs(fig.add_subplot(gs[0, 2:4]), vs, ylabel=False, annotate=False)
    draw_lm(fig.add_subplot(gs[0, 4:6]), ylabel=False)
    draw_wl(fig.add_subplot(gs[1, 1:3]))
    draw_et(fig.add_subplot(gs[1, 3:5]), et, ylabel=False)
    # Keep the summary plot clean: no annotations inside the axes.
    for ax in fig.axes:
        for text in list(ax.texts):
            text.remove()
    annotate_wl(fig.axes[3])
    fig.subplots_adjust(left=0.07, right=0.975, top=0.94, bottom=0.1)
    return fig


def fig_vs(vs):
    _, scores, cands, sel = vs
    end = cands[-1][0]
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(TEXT_WIDTH, 3.3),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.3},
    )
    draw_vs(ax1, vs)
    ax1.set_xlabel("")
    ax1.set_title("(a) training horizon", fontsize=LABEL + 1, color=INK, loc="left")
    ax2.plot(np.arange(1, EPOCHS + 1), scores, color=INK_2, lw=0.9)
    for ep, t, s in cands:
        ax2.axvline(ep, color=GRID, lw=0.6, zorder=0)
        is_sel = t == sel
        ax2.plot(
            ep,
            s,
            "o",
            ms=4.5 if is_sel else 3,
            mfc=GREEN if is_sel else "white",
            mec=GREEN if is_sel else VIOLET,
            mew=0.9,
            zorder=3,
        )
        ax2.text(ep, s + 0.035, f"{t}", fontsize=SMALL - 1, color=INK_2, ha="center")
    ax2.axvspan(end, EPOCHS, color=GREEN, alpha=0.06, lw=0)
    ax2.text(
        (end + EPOCHS) / 2,
        0.5 * (np.nanmax(scores) + np.nanmin(scores)),
        "restore best\ncandidate,\ncontinue at $T_{\\mathrm{VS}}$",
        fontsize=SMALL,
        color=GREEN,
        ha="center",
    )
    style_axes(ax2)
    ax2.set_xlim(0, EPOCHS)
    ax2.set_xlabel("epoch", fontsize=LABEL, color=INK_2)
    ax2.set_ylabel(
        "val. MSE ($T_{\\mathrm{val}}=10$,\nsmoothed)", fontsize=LABEL, color=INK_2
    )
    ax2.set_yticks([])
    ax2.set_title(
        "(b) smoothed validation score", fontsize=LABEL + 1, color=INK, loc="left"
    )
    fig.subplots_adjust(left=0.11, right=0.99, top=0.93, bottom=0.12)
    return fig


def fig_lm():
    n = 240
    ftle = ftle_series(n)
    # Standardize with a long reference series, as with training statistics.
    ref = ftle_series(4000, seed=7)
    T_l = max(1, T_BASE - config.SPREAD)
    T_h = min(T_BASE + config.SPREAD, T_MAX)
    T = mean_horizon(ftle, T_BASE, T_l, T_h, mean=ref.mean(), std=ref.std())
    T_r = np.random.default_rng(0).permutation(T)
    m = np.arange(n)

    fig, axes = plt.subplots(
        3, 1, figsize=(TEXT_WIDTH, 4.0), sharex=True, gridspec_kw={"hspace": 0.4}
    )
    for ax, title in zip(
        axes,
        (
            "(a) FTLE along the training trajectory",
            "(b) LM horizons",
            "(c) LMR horizons",
        ),
    ):
        ax.set_title(title, fontsize=LABEL + 1, color=INK, loc="left")
    ax = axes[0]
    ax.plot(m, ftle, color=RED, lw=1.0)
    mu = ref.mean()
    ax.axhline(mu, color=MUTED, lw=0.7, ls="--")
    ax.text(
        n - 1, mu + 0.12, "$\\mu_\\Lambda$", fontsize=SMALL, color=MUTED, ha="right"
    )
    ax.set_ylabel("FTLE $\\Lambda_m$", fontsize=LABEL, color=INK_2)
    ax.set_yticks([])

    for ax, vals, color, label in (
        (axes[1], T, VIOLET, "LM: $T_m$"),
        (axes[2], T_r, MUTED, "LMR: $\\tilde T_m = T_{\\pi(m)}$"),
    ):
        ax.step(m, vals, where="mid", color=color, lw=1.0)
        ax.set_ylim(T_l - 0.6, T_h + 0.6)
        ax.set_yticks([T_l, T_BASE, T_h])
        ax.set_yticklabels(
            ["$T_{\\mathrm{base}}-1$", "$T_{\\mathrm{base}}$", "$T_{\\mathrm{base}}+1$"]
        )
        ax.set_ylabel(label, fontsize=LABEL, color=INK_2)
    for ax in axes:
        style_axes(ax)
        ax.set_xlim(0, n - 1)
    axes[1].text(
        n - 1,
        T_h + 0.25,
        "high $\\Lambda_m$ $\\to$ shorter $T_m$",
        fontsize=SMALL,
        color=INK_2,
        ha="right",
    )
    axes[2].text(
        n - 1,
        T_h + 0.25,
        "same horizons, randomly permuted",
        fontsize=SMALL,
        color=INK_2,
        ha="right",
    )
    axes[2].set_xlabel(
        "sample index $m$ (position along the training trajectory)",
        fontsize=LABEL,
        color=INK_2,
    )
    fig.subplots_adjust(left=0.13, right=0.99, top=0.94, bottom=0.11)
    return fig


def fig_wl():
    lam = np.array([0.6, 2.0, 4.0, 8.0])
    w = wl_weights(lam)
    j = np.arange(1, T_BASE + 1)
    colors = [VIOLET, LIGHT_VIOLET, GREEN, RED]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(TEXT_WIDTH, 2.4),
        gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.32},
    )
    for lv, wv, c in zip(lam, w, colors):
        ax1.plot(j, wv, "o-", color=c, lw=1.1, ms=3, label=f"$\\Lambda_m={lv:g}$")
    ax1.axhline(config.WEIGHT_FLOOR, color=MUTED, lw=0.7, ls="--")
    ax1.text(1, config.WEIGHT_FLOOR + 0.03, "floor", fontsize=SMALL, color=MUTED)
    style_axes(ax1)
    ax1.set_xticks(j)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("rollout step $j$", fontsize=LABEL, color=INK_2)
    ax1.set_ylabel("step weight (unnormalized)", fontsize=LABEL, color=INK_2)
    ax1.set_xlim(0.7, 5.9)
    ax1.legend(
        fontsize=SMALL, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42)
    )
    ax1.set_title("(a) weight per step", fontsize=LABEL + 1, loc="left")

    lam_grid = np.linspace(0.1, 10, 200)
    wg = wl_weights(lam_grid)
    wg = wg / wg.sum(axis=1, keepdims=True)
    im = ax2.imshow(
        wg.T,
        aspect="auto",
        origin="lower",
        cmap=VIOLET_RAMP,
        extent=[lam_grid[0], lam_grid[-1], 0.5, T_BASE + 0.5],
    )
    ax2.plot(lam_grid, config.RHO / (lam_grid * DT), color=RED, lw=1.0, ls="--")
    ax2.text(
        6.2,
        T_BASE - 0.9,
        "$\\Lambda_m\\, j\\,\\Delta t = \\kappa$",
        fontsize=SMALL,
        color=RED,
    )
    ax2.set_ylim(0.5, T_BASE + 0.5)
    ax2.set_yticks(j)
    ax2.set_xlabel(
        "FTLE $\\Lambda_m$ of the initial state", fontsize=LABEL, color=INK_2
    )
    ax2.set_ylabel("rollout step $j$", fontsize=LABEL, color=INK_2)
    ax2.tick_params(colors=INK_2, labelsize=7)
    ax2.set_title("(b) normalized weights", fontsize=LABEL + 1, loc="left")
    cb = fig.colorbar(im, ax=ax2, pad=0.02)
    cb.ax.tick_params(labelsize=SMALL)
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.17)
    return fig


def fig_et(et):
    j = np.arange(1, T_MAX + 1)
    stages = [(0, "early", RED), (25, "mid", GREEN), (90, "late", VIOLET)]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH, 2.4), gridspec_kw={"wspace": 0.28}
    )
    for epoch, name, c in stages:
        e = et_error(j, et_one_step_error(epoch), 0.55)
        t_star = int(et_truncation(e[None], ET_TOL)[0])
        ax1.plot(j, e, color=c, lw=0.8, alpha=0.35)
        ax1.plot(
            j[:t_star],
            e[:t_star],
            "o-",
            color=c,
            lw=1.2,
            ms=3,
            label=f"epoch {epoch}: $T_{{\\mathrm{{ET}},m}}={t_star}$",
        )
    ax1.axhline(ET_TOL, color=INK_2, lw=0.8, ls="--")
    ax1.text(1.1, ET_TOL + 0.05, "tolerance $\\theta$", fontsize=SMALL, color=INK_2)
    ax1.axhline(np.sqrt(2), color=MUTED, lw=0.6, ls=":")
    ax1.text(
        T_MAX,
        np.sqrt(2) - 0.12,
        "saturation $\\sqrt{2}$",
        fontsize=SMALL,
        color=MUTED,
        ha="right",
    )
    style_axes(ax1)
    ax1.set_xticks(j)
    ax1.set_ylim(0, 1.55)
    ax1.set_xlabel("rollout step $j$", fontsize=LABEL, color=INK_2)
    ax1.set_ylabel("forecast error $e_m(j)$", fontsize=LABEL, color=INK_2)
    ax1.legend(fontsize=SMALL, frameon=False, loc="upper left")
    ax1.set_title("(a) truncation of one sample", fontsize=LABEL + 1, loc="left")

    draw_et(ax2, et)
    for epoch, _, c in stages:
        ax2.axvline(epoch, color=c, lw=0.7, ls=":")
    ax2.set_title("(b) training horizon over epochs", fontsize=LABEL + 1, loc="left")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.17)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = parser.parse_args()

    apply_rc()
    vs = vs_horizon()
    et = et_horizon()
    for name, fig in (
        ("overview", fig_overview(vs, et)),
        ("vs", fig_vs(vs)),
        ("lm", fig_lm()),
        ("wl", fig_wl()),
        ("et", fig_et(et)),
    ):
        save_figure(
            fig, f"horizon_schematic_{name}.{args.format}", save_dir=args.out, dpi=200
        )


if __name__ == "__main__":
    main()
