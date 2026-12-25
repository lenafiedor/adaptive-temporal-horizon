"""Redraw the multi-system thesis figures from the saved evaluation results.

Rows (or column groups) follow the order of increasing complexity:
Rössler, Lorenz-63, Lorenz-96.

Inputs:
  experiments/<system>/evaluation/dt_<dt>/...   per-method MSE and g(T) results
  scripts/thesis/data/{numbers,vpt,optimal_horizon_budget}.json

Outputs go to experiments/thesis_results (PDF) and its preview/ folder (PNG).

Usage (from repo root): .venv/bin/python -m scripts.thesis.make_thesis_figures [--copy-to thesis/figs]
"""

import argparse
import glob
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    LogNorm,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from adaptive_horizon.visualization.style import (
    GREEN,
    HORIZON_RAMP,
    INK,
    INK_2,
    LIGHT_VIOLET,
    METHOD_COLORS,
    MUTED,
    NEUTRAL,
    RED,
    TEXT_WIDTH,
    VIOLET,
    apply_rc,
    style_axes,
)

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
OUT = EXP / "thesis_results"
DATA = Path(__file__).resolve().parent / "data"

SYSTEMS = [("rossler", "Rössler"), ("lorenz", "Lorenz-63"), ("lorenz96", "Lorenz-96")]
DTS = [("05", "0.05"), ("08", "0.08"), ("1", "0.1")]
T_RANGE = np.arange(1, 11)

METHOD_STYLE = {
    "fixed20": {"label": "Fixed, 20 ep ($T^*$)", "color": MUTED, "ls": "--"},
    "fixed200": {"label": "Fixed, 200 ep ($T^*$)", "color": INK, "ls": "--"},
    "budget": {"label": "LM, equal budget", "color": METHOD_COLORS["lm"], "ls": "--"},
    "lm": {"label": "LM", "color": METHOD_COLORS["lm"], "ls": "-"},
    "lmr": {"label": "LMR", "color": METHOD_COLORS["lmr"], "ls": "-"},
    "ls": {"label": "LS", "color": METHOD_COLORS["ls"], "ls": "-"},
    "vs": {"label": "VS", "color": METHOD_COLORS["vs"], "ls": "-"},
    "wl": {"label": "WL", "color": METHOD_COLORS["wl"], "ls": "-"},
    "et_budget": {
        "label": "ET, equal budget",
        "color": METHOD_COLORS["et"],
        "ls": "--",
    },
    "et": {"label": "ET", "color": METHOD_COLORS["et"], "ls": "-"},
}
METHOD_DIRS = {
    "budget": "lm_budget",
    "lm": "lm_200",
    "lmr": "lmr_200",
    "ls": "ls_200",
    "vs": "vs_200",
    "wl": "wl_200",
    "et_budget": "et_budget",
    "et": "et_200",
}

TITLE_KW = {"fontsize": 9, "loc": "left", "color": INK}
LABEL_KW = {"fontsize": 7.5, "color": INK_2}


# --------------------------------------------------------------------------- data


def _one(pattern):
    files = sorted(glob.glob(str(pattern)))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one file for {pattern}, found {len(files)}")
    return json.loads(Path(files[0]).read_text())


def method_results(system, d, method):
    pat = METHOD_DIRS[method].format(d=d)
    return _one(EXP / system / "evaluation" / f"dt_{d}" / pat / "*mse_results*.json")


def fixed_by_eval(results):
    """{train_T: array of median MSE over eval_T = 1..10} from a results file."""
    return {
        r["train_T"]: np.array([e["median"] for e in r["by_eval_T"]])
        for r in results["summary"]["fixed"]
    }


def adaptive_by_eval(results):
    return np.array([e["median"] for e in results["summary"]["adaptive"]["by_eval_T"]])


def gradient_summaries(system, d):
    out = {}
    for f in glob.glob(
        str(EXP / system / "evaluation" / f"dt_{d}" / "gradient_scaling_200" / "*.json")
    ):
        out.update(json.loads(Path(f).read_text())["summary"])
    return out


NUMBERS = json.loads((DATA / "numbers.json").read_text())


def _add_medians():
    """Median MSE per method (pooled over seeds and T_val), from the evaluations."""
    for sys_, _ in SYSTEMS:
        for d, _ in DTS:
            for scope, val_Ts in (("T1", {1}), ("all", set(range(1, 11)))):
                n = NUMBERS[f"{sys_}_dt{d}"][scope]
                n["median"] = {
                    f"fixed{e}": min(n[f"curve_{e}"].values()) for e in (20, 200)
                }
                for m in METHOD_DIRS:
                    n["median"][m] = float(
                        np.median(
                            [
                                r["mse"]
                                for r in method_results(sys_, d, m)[
                                    "evaluation_records"
                                ]
                                if r["model_type"] == "adaptive"
                                and r["val_T"] in val_Ts
                            ]
                        )
                    )


_add_medians()
VPT = json.loads((DATA / "vpt.json").read_text())
OPT = json.loads((DATA / "optimal_horizon_budget.json").read_text())


# ------------------------------------------------------------------------ helpers


def save(fig, name):
    (OUT / "preview").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / "preview" / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}")


def grid(height, sharey="row"):
    fig, axes = plt.subplots(
        3, 3, figsize=(TEXT_WIDTH, height), sharex=True, sharey=sharey
    )
    for ax in axes.flat:
        style_axes(ax)
    return fig, axes


def log_ticks(
    ax,
    ticks=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20, 50, 100),
):
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def panel_title(ax, name, dt):
    ax.set_title(rf"{name}, $\Delta t$ = {dt}", **TITLE_KW)


# ------------------------------------------------------------------------ figures


def validation_curves(method=None):
    """Fixed-horizon validation curves (200 epochs); with `method`, the median
    error of that adaptive method at each T_val as a dashed line of the same color."""
    fig, axes = grid(6.6)
    cmap = ListedColormap(HORIZON_RAMP(np.linspace(0, 1, 10)))
    for i, (sys_, name) in enumerate(SYSTEMS):
        for j, (d, dt) in enumerate(DTS):
            ax = axes[i, j]
            # equal-budget methods are compared with the 20-epoch fixed models
            budget = method in ("budget", "et_budget")
            curves = fixed_by_eval(
                method_results(sys_, d, "budget" if budget else "lm")
            )
            mat = np.array([curves[T] for T in T_RANGE])  # train_T x eval_T
            adaptive = (
                adaptive_by_eval(method_results(sys_, d, method)) if method else None
            )
            for k in range(10):
                col = cmap(k)
                if adaptive is not None:
                    ax.axhline(adaptive[k], color=col, ls="--", lw=0.9, zorder=1)
                ax.plot(
                    T_RANGE, mat[:, k], color=col, lw=1.3, marker="o", ms=2.5, zorder=2
                )
                if adaptive is not None:
                    continue  # no optimum markers in the method overlays
                b = int(np.argmin(mat[:, k]))
                ax.plot(
                    T_RANGE[b],
                    mat[b, k],
                    "o",
                    color=col,
                    ms=6,
                    mec="white",
                    mew=0.8,
                    zorder=3,
                )
            ax.set_yscale("log")
            log_ticks(ax)
            panel_title(ax, name, dt)
        for j in (1, 2):
            axes[i, j].tick_params(labelleft=False)
    for ax in axes[-1]:
        ax.set_xticks([1, 4, 7, 10])
    fig.tight_layout(rect=(0.03, 0.095, 1, 1))
    fig.supylabel("Median validation MSE", x=0.01, **LABEL_KW)
    fig.supxlabel("Training horizon $T$", y=0.085, **LABEL_KW)
    cax = fig.add_axes([0.27, 0.035, 0.54, 0.015])
    norm = BoundaryNorm(np.arange(0.5, 11.5), 10)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
    )
    cb.set_ticks(T_RANGE)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.outline.set_visible(False)
    cb.set_label(r"Validation horizon $T_{\mathrm{val}}$", **LABEL_KW)
    save(fig, f"validation_curves_{method}" if method else "validation_curves")


def validation_curves_lm():
    validation_curves("lm")


def validation_curves_et():
    validation_curves("et")


def validation_curves_budget():
    validation_curves("budget")


def validation_curves_et_budget():
    validation_curves("et_budget")


def fixed_horizon_curves():
    fig, axes = grid(6.0, sharey=False)
    for i, (sys_, name) in enumerate(SYSTEMS):
        for j, (d, dt) in enumerate(DTS):
            ax = axes[i, j]
            n = NUMBERS[f"{sys_}_dt{d}"]
            c20 = np.array([n["all"]["curve_20"][str(T)] for T in T_RANGE])
            c200 = np.array([n["all"]["curve_200"][str(T)] for T in T_RANGE])
            ref = c200.min()
            for c, col, Ts, lab in (
                (c20, VIOLET, n["all"]["T_star_20"], "Fixed, 20 epochs"),
                (c200, GREEN, n["all"]["T_star_200"], "Fixed, 200 epochs"),
            ):
                ax.plot(
                    T_RANGE, c / ref, color=col, lw=1.5, marker="o", ms=3, label=lab
                )
                ax.plot(
                    Ts,
                    c[Ts - 1] / ref,
                    "o",
                    color=col,
                    ms=7,
                    mec="white",
                    mew=0.8,
                    zorder=3,
                )
            ax.axvline(
                n["meta"]["base_T"],
                color=MUTED,
                ls="--",
                lw=1.2,
                label=r"$T_{\mathrm{base}}$ (LM)",
            )
            ax.set_yscale("log")
            log_ticks(ax, (1, 1.5, 2, 3, 5, 10, 20, 50))
            panel_title(ax, name, dt)
    for ax in axes[-1]:
        ax.set_xticks(T_RANGE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # one shared label per axis; leave room for them and the legend
    fig.tight_layout(rect=(0.03, 0.07, 1, 1))
    fig.supylabel("Median MSE / best 200-epoch MSE", x=0.01, **LABEL_KW)
    fig.supxlabel("Training horizon $T$", y=0.045, **LABEL_KW)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    save(fig, "fixed_horizon_curves")


def method_curves():
    fig, axes = grid(6.6)
    for i, (sys_, name) in enumerate(SYSTEMS):
        for j, (d, dt) in enumerate(DTS):
            ax = axes[i, j]
            n = NUMBERS[f"{sys_}_dt{d}"]["all"]
            curves = {
                "fixed20": fixed_by_eval(method_results(sys_, d, "budget"))[
                    n["T_star_20"]
                ],
                "fixed200": fixed_by_eval(method_results(sys_, d, "lm"))[
                    n["T_star_200"]
                ],
            }
            for m in METHOD_DIRS:
                curves[m] = adaptive_by_eval(method_results(sys_, d, m))
            for m in [
                "fixed20",
                "fixed200",
                "budget",
                "et_budget",
                "lm",
                "lmr",
                "ls",
                "vs",
                "wl",
                "et",
            ]:
                st = METHOD_STYLE[m]
                ax.plot(
                    T_RANGE,
                    curves[m],
                    color=st["color"],
                    ls=st["ls"],
                    lw=1.5,
                    marker="o",
                    ms=2.5,
                    label=st["label"],
                )
            ax.set_yscale("log")
            log_ticks(ax)
            panel_title(ax, name, dt)
        axes[i, 0].set_ylabel("Median validation MSE", **LABEL_KW)
        for j in (1, 2):
            axes[i, j].tick_params(labelleft=False)
    for ax in axes[-1]:
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xlabel(r"Validation horizon $T_{\mathrm{val}}$", **LABEL_KW)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    save(fig, "method_curves")


def _heatmap(rows, name, height):
    cmap = LinearSegmentedColormap.from_list("neutral_red", [NEUTRAL, RED])
    norm = LogNorm(1, 4)
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    scopes = [
        ("T1", r"(a) $T_{\mathrm{val}} = 1$"),
        ("all", r"(b) All $T_{\mathrm{val}}$"),
    ]
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 0.035],
        wspace=0.12,
        hspace=0.7,
        left=0.17,
        right=0.9,
        top=0.9,
        bottom=0.08,
    )
    for s, (scope, scope_label) in enumerate(scopes):
        inner = outer[s, 0].subgridspec(1, 3, wspace=0.04)
        for g, (sys_, sname) in enumerate(SYSTEMS):
            ax = fig.add_subplot(inner[0, g])
            vals = np.array(
                [
                    [NUMBERS[f"{sys_}_dt{d}"][scope]["median"][m] for d, _ in DTS]
                    for m, _ in rows
                ]
            )
            ratio = vals / vals.min(axis=0, keepdims=True)
            ax.imshow(ratio, cmap=cmap, norm=norm, aspect="auto")
            for r in range(len(rows)):
                for c in range(3):
                    best = ratio[r, c] == 1
                    ax.text(
                        c,
                        r,
                        f"{vals[r, c] * 1e3:.3g}"
                        if vals[r, c] * 1e3 >= 100
                        else f"{vals[r, c] * 1e3:#.3g}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if ratio[r, c] > 2.5 else INK,
                        fontweight="bold" if best else "normal",
                    )
            ax.set_xticks(range(3), [dt for _, dt in DTS])
            ax.set_xticks(np.arange(-0.5, 3), minor=True)
            ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
            ax.grid(which="minor", color="white", lw=2.5)
            ax.tick_params(which="both", length=0, labelsize=7, colors=INK_2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(sname, fontsize=9, color=INK)
            if g == 0:
                ax.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=7.5)
            else:
                ax.set_yticks([])
            if g == 1:
                ax.set_xlabel(r"$\Delta t$", fontsize=7, color=INK_2)
            if g == 0:
                ax.annotate(
                    scope_label,
                    xy=(0, 1),
                    xycoords="axes fraction",
                    xytext=(-4, 26),
                    textcoords="offset points",
                    fontsize=9,
                    color=INK,
                )
    cax = fig.add_subplot(outer[:, 1])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    ticks = [1, 2**0.5, 2, 2**1.5, 4]
    cb.set_ticks(ticks, labels=["1", "1.41", "2", "2.83", r"$\geq$4"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.outline.set_visible(False)
    cb.set_label("MSE relative to best in column", **LABEL_KW)
    save(fig, name)


def mse_heatmaps():
    _heatmap(
        [
            ("fixed200", "Fixed, 200 ep ($T^*$)"),
            ("lm", "LM"),
            ("lmr", "LMR"),
            ("ls", "LS"),
            ("vs", "VS"),
            ("wl", "WL"),
            ("et", "ET"),
        ],
        "mse_heatmap_200",
        6.1,
    )
    _heatmap(
        [
            ("fixed20", "Fixed, 20 ep ($T^*$)"),
            ("budget", "LM, equal budget"),
            ("et_budget", "ET, equal budget"),
        ],
        "mse_heatmap_budget",
        3.6,
    )


def optimal_horizon_budget():
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(TEXT_WIDTH, 4.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    x = np.array([g * 3.6 + k for g in range(3) for k in range(3)], dtype=float)
    off = 0.17
    for c, (scope, title) in enumerate(
        [("T1", r"$T_{\mathrm{val}} = 1$"), ("all", r"$T_{\mathrm{val}} = 1$–$10$")]
    ):
        top, bot = axes[0, c], axes[1, c]
        style_axes(top), style_axes(bot)
        excess = []
        for xi, ((sys_, _), (d, _)) in zip(x, [(s, dd) for s in SYSTEMS for dd in DTS]):
            o = OPT[f"{sys_}_dt{d}_{scope}"]
            for dx, key, iqr, col in (
                (-off, "T_star_20", "seed_iqr_fixed20", VIOLET),
                (off, "T_star_200", "seed_iqr_fixed200", GREEN),
            ):
                lo, hi = o[iqr]
                top.plot(
                    [xi + dx] * 2,
                    [lo, hi],
                    color=col,
                    alpha=0.3,
                    lw=5,
                    solid_capstyle="butt",
                )
                top.plot(
                    xi + dx,
                    o[key],
                    "o",
                    color=col,
                    ms=6,
                    mec="white",
                    mew=0.8,
                    zorder=3,
                )
            if o["T_star_20"] != o["T_star_200"]:
                top.annotate(
                    "",
                    xy=(xi + off, o["T_star_200"]),
                    xytext=(xi - off, o["T_star_20"]),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": INK_2,
                        "lw": 0.9,
                        "shrinkA": 4,
                        "shrinkB": 4,
                    },
                    zorder=2,
                )
            excess.append(100 * o["excess_200_at_T_star_20"])
        bot.bar(x, excess, width=0.55, color="#878580")
        top.set_title(f"({'ab'[c]}) Optimal horizon, {title}", **TITLE_KW)
        bot.set_title(f"({'cd'[c]}) Excess MSE, {title}", **TITLE_KW)
        top.set_ylim(0.5, 10.5)
        top.set_yticks(T_RANGE)
        bot.set_ylim(0, 20)
        bot.set_xticks(x, [dt for _ in SYSTEMS for _, dt in DTS])
        bot.tick_params(axis="x", labelsize=6.5)
        for g, (_, sname) in enumerate(SYSTEMS):
            bot.text(
                g * 3.6 + 1,
                -0.42,
                sname,
                transform=bot.get_xaxis_transform(),
                ha="center",
                fontsize=8.5,
                color=INK,
            )
    axes[0, 0].set_ylabel("Optimal fixed horizon $T^*$", **LABEL_KW)
    axes[1, 0].set_ylabel("Excess MSE at 200 ep\nwhen using $T^*_{20}$ (%)", **LABEL_KW)
    handles = [
        Line2D([], [], marker="o", ls="", color=VIOLET, label="Fixed, 20 epochs"),
        Line2D([], [], marker="o", ls="", color=GREEN, label="Fixed, 200 epochs"),
        Patch(color="#c8c7c2", label="IQR of per-seed optima"),
    ]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    save(fig, "optimal_horizon_budget")


def vpt():
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(TEXT_WIDTH, 6.2),
        sharex="col",
        sharey="row",
        gridspec_kw={"width_ratios": [1, 2.6]},
    )
    vpt_style = {
        "fixed": {"label": r"Fixed ($T^*$)", "color": INK},
        "lm": {"label": "LM", "color": METHOD_COLORS["lm"]},
        "lmr": {"label": "LMR", "color": METHOD_COLORS["lmr"]},
        "ls": {"label": "LS", "color": METHOD_COLORS["ls"]},
        "vs": {"label": "VS", "color": METHOD_COLORS["vs"]},
        "wl": {"label": "WL", "color": METHOD_COLORS["wl"]},
        "et": {"label": "ET", "color": METHOD_COLORS["et"]},
    }
    panels = [
        ("equal budget", [("fixed20", "fixed"), ("budget", "lm"), ("et_budget", "et")]),
        (
            "200 epochs",
            [
                ("fixed200", "fixed"),
                ("lm", "lm"),
                ("lmr", "lmr"),
                ("ls", "ls"),
                ("vs", "vs"),
                ("wl", "wl"),
                ("et", "et"),
            ],
        ),
    ]
    for i, (sys_, name) in enumerate(SYSTEMS):
        for c, (pname, methods) in enumerate(panels):
            ax = axes[i, c]
            style_axes(ax)
            k = len(methods)
            spread = 0.45 if k == 3 else 0.78
            offs = np.linspace(-spread / 2, spread / 2, k)
            for j, (d, _) in enumerate(DTS):
                v = VPT[f"{sys_}_dt{d}"]
                for dx, (m, st_key) in zip(offs, methods):
                    st = vpt_style[st_key]
                    ax.plot(
                        [j + dx] * 2,
                        v[m]["iqr"],
                        color=st["color"],
                        alpha=0.35,
                        lw=3.5,
                        solid_capstyle="butt",
                    )
                    ax.plot(
                        j + dx,
                        v[m]["median"],
                        "o",
                        color=st["color"],
                        ms=5,
                        label=st["label"],
                    )
            ax.set_title(name, **TITLE_KW)
            if i == 0:
                ax.annotate(
                    f"({'ab'[c]}) {pname.capitalize()}",
                    xy=(0, 1),
                    xycoords="axes fraction",
                    xytext=(0, 20),
                    textcoords="offset points",
                    fontsize=9.5,
                    color=INK,
                )
            ax.set_xticks(range(3), [dt for _, dt in DTS])
            ax.set_xlim(-0.55, 2.55)
        axes[i, 0].set_ylabel("VPT (Lyapunov times)", **LABEL_KW)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\Delta t$", **LABEL_KW)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(
        uniq.values(),
        uniq.keys(),
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=8,
    )
    save(fig, "vpt")


def gradient_scaling():
    fig, axes = grid(6.6)
    for i, (sys_, name) in enumerate(SYSTEMS):
        for j, (d, dt) in enumerate(DTS):
            ax = axes[i, j]
            g = gradient_summaries(sys_, d)
            t_star = NUMBERS[f"{sys_}_dt{d}"]["all"]["T_star_200"]
            series = [
                ("INIT", "Untrained", "#9a9994", ":"),
                ("T1", "Fixed, $T = 1$", LIGHT_VIOLET, "--"),
                (f"T{t_star}", r"Fixed, $T = T^*_{\mathrm{all}}$", INK, "--"),
                ("T10", "Fixed, $T = 10$", GREEN, "--"),
                ("LM", "LM", VIOLET, "-"),
            ]
            for key, lab, col, ls in series:
                s = g[key]
                ci = np.array(s["ci"])
                ax.fill_between(s["T"], ci[:, 0], ci[:, 1], color=col, alpha=0.15, lw=0)
                z = 3 if key == f"T{t_star}" else 2  # stays visible when T* = 10
                ax.plot(
                    s["T"],
                    s["median"],
                    color=col,
                    ls=ls,
                    lw=1.6,
                    zorder=z,
                    marker="o" if ls != "-" else None,
                    ms=2.5,
                    label=lab,
                )
            ax.set_yscale("log")
            panel_title(ax, name, dt)
        axes[i, 0].set_ylabel("$g(T)$, median over seeds", **LABEL_KW)
        for j in (1, 2):
            axes[i, j].tick_params(labelleft=False)
    for ax in axes[-1]:
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xlabel("Horizon $T$ of the loss", **LABEL_KW)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    save(fig, "gradient_scaling")


FIGURES = [
    validation_curves,
    validation_curves_lm,
    validation_curves_et,
    validation_curves_budget,
    validation_curves_et_budget,
    fixed_horizon_curves,
    method_curves,
    mse_heatmaps,
    optimal_horizon_budget,
    vpt,
]
PDFS = [
    "validation_curves",
    "validation_curves_lm",
    "validation_curves_et",
    "validation_curves_budget",
    "validation_curves_et_budget",
    "fixed_horizon_curves",
    "method_curves",
    "mse_heatmap_200",
    "mse_heatmap_budget",
    "optimal_horizon_budget",
    "vpt",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copy-to", type=Path, help="also copy the PDFs to this folder"
    )
    args = parser.parse_args()
    apply_rc()
    for make in FIGURES:
        make()
    if args.copy_to:
        for name in PDFS:
            shutil.copy(OUT / f"{name}.pdf", args.copy_to / f"{name}.pdf")
        print(f"copied {len(PDFS)} PDFs to {args.copy_to}")


if __name__ == "__main__":
    main()
