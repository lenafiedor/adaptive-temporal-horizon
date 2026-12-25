"""Figure and table of the Santa Fe laser experiment for the thesis.

One budget, as for the simulated systems: the 20-epoch sweep over T = 1..10.
Statistics (pooled medians, std, sign tests) are those of make_result_tables.py.

Inputs:
  experiments/santafe-laser/data/laser.dat                       recording
  experiments/santafe-laser/evaluation/budget/<method>/*.json     cross-validation

Outputs: experiments/thesis_results/santafe.pdf (+ preview PNG) and
thesis/tables/table_santafe.tex.

Usage (from repo root): .venv/bin/python -m scripts.thesis.make_santafe_results [--copy-to thesis/figs]
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from adaptive_horizon.visualization.style import (
    INK,
    INK_2,
    METHOD_COLORS,
    MUTED,
    TEXT_WIDTH,
    apply_rc,
    style_axes,
)
from scripts.thesis.make_result_tables import (
    SCOPES,
    by_seed,
    cell,
    holm,
    mark,
    pooled_median,
    regime,
    seed_values,
    sign_test,
)

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "santafe-laser"
OUT = ROOT / "experiments" / "thesis_results"
TABLE = ROOT / "thesis" / "tables" / "table_santafe.tex"
T_RANGE = list(range(1, 11))

# Same abbreviations and colors as make_thesis_figures.py.
METHODS = [
    ("linear-scheduler", "LS", METHOD_COLORS["ls"]),
    ("validation-search", "VS", METHOD_COLORS["vs"]),
    ("lyapunov-mean", "LM", METHOD_COLORS["lm"]),
    ("lyapunov-mean-random", "LMR", METHOD_COLORS["lmr"]),
    ("weighted-loss", "WL", METHOD_COLORS["wl"]),
    ("error-truncated", "ET", METHOD_COLORS["et"]),
]
LABEL_KW = {"fontsize": 7.5, "color": INK_2}


def load_records():
    records = {}
    for method, *_ in METHODS:
        folder = EXP / "evaluation" / "budget" / method
        path = max(folder.glob("budget_mse_results_dt_1_0_T10_*.json"))
        records[method] = json.loads(path.read_text())["evaluation_records"]
    return records


def collect(records):
    methods = [(m, None, abbr) for m, abbr, _ in METHODS]
    out = {}
    for scope, val_Ts in SCOPES.items():
        T_star, groups = regime(records, methods, val_Ts)
        values = {k: seed_values(g) for k, g in groups.items()}
        pairs = {m: (m, "fixed") for m, *_ in METHODS}
        pairs["lmr_vs_lm"] = ("lyapunov-mean-random", "lyapunov-mean")
        tests = {}
        for key, (a, b) in pairs.items():
            seeds = sorted(set(values[a]) & set(values[b]))
            wins = sum(values[a][s] < values[b][s] for s in seeds)
            tests[key] = {
                "wins": wins,
                "n": len(seeds),
                "p": sign_test(wins, len(seeds)),
            }
        for t, p in zip(tests.values(), holm([t["p"] for t in tests.values()])):
            t["p_holm"] = float(p)
        out[scope] = {"T_star": T_star, "groups": groups, "tests": tests}
    return out


def write_table(res):
    best = {
        s: min(r["groups"], key=lambda k: pooled_median(r["groups"][k]))
        for s, r in res.items()
    }
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        (
            r"  \caption{Santa Fe laser, equal budget: median test MSE "
            r"($\times 10^{-3}$, $\pm$ std over seeds). Wins: seeds beating the "
            r"fixed model at $T^*$; \textdagger/\textdaggerdbl: $p<0.05$/$p<0.01$ "
            r"(Holm-corrected sign test). $T^*$ given as "
            r"$T^*_{\mathrm{T1}}/T^*_{\mathrm{all}}$; bold: best.}"
        ),
        r"  \label{tab:results-santafe}",
        r"  \small",
        r"  \begin{tabular}{l cc cc}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{$T_{\mathrm{val}}=1$} & \multicolumn{2}{c}{All $T_{\mathrm{val}}$} \\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"    Method & MSE & Wins & MSE & Wins \\",
        r"    \midrule",
    ]
    for key, label in [
        ("fixed", f"Fixed ($T^*={res['T1']['T_star']}/{res['all']['T_star']}$)"),
        *((m, abbr) for m, abbr, _ in METHODS),
    ]:
        parts = [label]
        for scope, r in res.items():
            parts.append(cell(r["groups"], key, best[scope] == key))
            t = r["tests"].get(key)
            parts.append(f"{t['wins']}/{t['n']}{mark(t)}" if t else "--")
        lines.append("    " + " & ".join(parts) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    TABLE.write_text("\n".join(lines))
    print(f"wrote {TABLE.relative_to(ROOT)}")


def curve(records, model_type, train_T=None):
    return [pooled_median(by_seed(records, [T], model_type, train_T)) for T in T_RANGE]


def draw(records, res, copy_to):
    apply_rc()
    fig, axes = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH, 2.1), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    raw = np.loadtxt(EXP / "data" / "laser.dat")
    ax = axes[0]
    window = slice(0, 600)
    ax.plot(np.arange(len(raw))[window], raw[window], color=INK, lw=0.45)
    ax.set_xlabel("Sample", **LABEL_KW)
    ax.set_ylabel("Intensity", **LABEL_KW)
    ax.set_title("(a) Recording", fontsize=8, color=INK)

    ax = axes[1]
    ax.plot(
        T_RANGE,
        curve(records["error-truncated"], "fixed", res["all"]["T_star"]),
        "--",
        color=MUTED,
        lw=1.1,
        label=r"Fixed ($T^*$)",
    )
    for method, abbr, color in METHODS:
        ax.plot(
            T_RANGE,
            curve(records[method], "adaptive"),
            "o-",
            color=color,
            ms=2.2,
            lw=0.9,
            label=abbr,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.01, 0.02, 0.05, 0.1]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel(r"Validation horizon $T_{\mathrm{val}}$", **LABEL_KW)
    ax.set_ylabel("Median test MSE", **LABEL_KW)
    ax.set_title("(b) Equal budget", fontsize=8, color=INK)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=6,
        frameon=False,
        handlelength=1.6,
    )
    for ax in axes:
        style_axes(ax)
    fig.tight_layout(w_pad=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "santafe.pdf", bbox_inches="tight")
    (OUT / "preview").mkdir(exist_ok=True)
    fig.savefig(OUT / "preview" / "santafe.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote santafe")
    if copy_to:
        shutil.copy(OUT / "santafe.pdf", Path(copy_to) / "santafe.pdf")


def report(records, res):
    for scope, r in res.items():
        ref = pooled_median(r["groups"]["fixed"])
        print(f"{scope}: T*={r['T_star']} fixed {ref:.5f}")
        for m, abbr, _ in METHODS:
            v, t = pooled_median(r["groups"][m]), r["tests"][m]
            print(f"  {abbr:4}{v:.5f} {100 * (v / ref - 1):+.1f}% {t}")
        print("  LMR vs LM", r["tests"]["lmr_vs_lm"])
        fixed = records["error-truncated"]
        for T in T_RANGE:
            v = pooled_median(by_seed(fixed, SCOPES[scope], "fixed", T))
            print(f"  fixed T={T}: {v:.5f}")
    print("fixed", np.round(curve(fixed, "fixed", res["all"]["T_star"]), 4))
    for m, abbr, _ in METHODS:
        print(abbr, np.round(curve(records[m], "adaptive"), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy-to", default=None)
    args = parser.parse_args()
    records = load_records()
    res = collect(records)
    report(records, res)
    write_table(res)
    draw(records, res, args.copy_to)


if __name__ == "__main__":
    main()
