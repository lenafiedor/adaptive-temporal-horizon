"""Table of the thesis on training beyond T_max = 10 (tables/table_uncapped.tex).

Fixed horizons T = 10..30 and ET with T_max = 30, evaluated by the MSE averaged
over rollouts of H steps. Reads experiments/analysis/uncapped.json (written by
analyze_uncapped.py); no model is evaluated here.

Usage (from repo root): .venv/bin/python -m scripts.thesis.make_uncapped_table
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "experiments" / "analysis" / "uncapped.json"
OUT = ROOT / "thesis" / "tables" / "table_uncapped.tex"

COLUMNS = [("rossler", 0.05), ("rossler", 0.08), ("rossler", 0.1), ("lorenz", 0.05)]
NAMES = {"rossler": "Rössler", "lorenz": "Lorenz-63"}
FIXED = [10, 12, 15, 20, 30]
TOLS = ["0.3", "0.7", "1.0"]

HEAD = r"""\begin{table}[htbp]
  \centering
  \caption{Training beyond $T_{\max} = 10$ (200 epochs), evaluated by the MSE averaged over rollouts of $H$ steps. Fixed horizon: median MSE ($\times 10^{-3}$) over seeds; $T = 10$ is the best horizon of the original range in every row. ET with $T_{\max} = 30$: relative difference of the median MSE to the best fixed-horizon model of the same row (negative: ET is better); $^{*}$: 95\% seed-bootstrap interval excludes zero. Bold: best fixed horizon and best tolerance per row.}
  \label{tab:uncapped}
  \small
  \setlength{\tabcolsep}{3pt}
  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l c c ccccc ccc}
    \toprule
    & & & \multicolumn{5}{c}{Fixed horizon $T$} & \multicolumn{3}{c}{ET, tolerance $\theta$} \\
    \cmidrule(lr){4-8}\cmidrule(lr){9-11}
"""
TAIL = r"""    \bottomrule
  \end{tabular*}
\end{table}
"""


def half_up(x, digits):
    return Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def mse(x):
    x *= 1e3
    return str(half_up(x, 2 if x < 9.995 else 1 if x < 99.95 else 0))


def main():
    data = {(r["system"], r["dt"]): r["by_H"] for r in json.loads(SRC.read_text())}
    lines = [
        "    System & $\\Delta t$ & $H$ & "
        + " & ".join(map(str, FIXED))
        + " & "
        + " & ".join(TOLS)
        + " \\\\"
    ]
    for system, dt in COLUMNS:
        lines.append("    \\midrule")
        for i, (H, h) in enumerate(data[system, dt].items()):
            med = {k: s["median"] for k, s in h["stats"].items()}
            assert h["best_fixed_T_le_10"] == "fixed_T10"
            assert all(
                h["stats"][k]["n"] == 20
                for k in [f"fixed_T{T}" for T in FIXED] + [f"et30_{t}" for t in TOLS]
            )
            cells = []
            for T in FIXED:
                v = mse(med[f"fixed_T{T}"])
                cells.append(
                    f"$\\mathbf{{{v}}}$"
                    if h["best_fixed"] == f"fixed_T{T}"
                    else f"${v}$"
                )
            best = min(TOLS, key=lambda t: med[f"et30_{t}"])
            for t in TOLS:
                c = h["vs_best_fixed"][f"et30_{t}"]
                r = int(half_up(100 * c["rel_median_diff"], 0))
                v = f"{r:+}\\%" if r else "0\\%"
                v = f"\\mathbf{{{v}}}" if t == best else v
                star = "^{*}" if c["ci95"][0] > 0 or c["ci95"][1] < 0 else ""
                cells.append(f"${v}{star}$")
            head = f"{NAMES[system]} & {dt:g}" if i == 0 else "&"
            lines.append(f"    {head} & {H} & " + " & ".join(cells) + " \\\\")
    OUT.write_text(HEAD + "\n".join(lines) + "\n" + TAIL)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
