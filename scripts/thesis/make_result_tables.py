"""Per-system result tables of the thesis (tables/table_<system>.tex).

Per seed and scope, the error is the median MSE over the validation horizons in
the scope (T_val = 1, or T_val = 1..10). Each cell gives the median over all
(seed, T_val) records and the std over per-seed values; wins = seeds on which a
method beats the fixed model at T* of the same regime (same seed), with a
two-sided exact sign test, Holm-corrected over all tests of a (dt, scope) block,
including LMR vs LM. Only the body of each table is rewritten; its caption and
header are kept.

--no-et reproduces the tables without error truncation (consistency check).

Usage (from repo root): .venv/bin/python -m scripts.thesis.make_result_tables [--no-et] [--check]
"""

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path("experiments")
TABLES = Path("thesis/tables")
SYSTEMS = {
    "rossler": EXP / "rossler",
    "rossler_small": EXP / "rossler" / "small",
    "lorenz": EXP / "lorenz",
    "lorenz96": EXP / "lorenz96",
}
DTS = [("05", "0.05"), ("08", "0.08"), ("1", "0.1")]
SCOPES = {"T1": [1], "all": list(range(1, 11))}
# (key, evaluation folder, row label)
BUDGET = [
    ("budget", "lm_budget", "LM"),
    ("et_budget", "et_budget", "ET"),
]
EPOCHS_200 = [
    ("lm", "lm_200", "LM"),
    ("lmr", "lmr_200", "LMR"),
    ("ls", "ls_200", "LS"),
    ("vs", "vs_200", "VS"),
    ("wl", "wl_200", "WL"),
    ("et", "et_200", "ET"),
]


def load(root, d, pattern):
    files = sorted(
        glob.glob(
            str(
                root
                / "evaluation"
                / f"dt_{d}"
                / pattern.format(d=d)
                / "*mse_results*.json"
            )
        )
    )
    return json.load(open(files[-1]))["evaluation_records"] if files else None


def by_seed(records, val_Ts, model_type, train_T=None):
    out = defaultdict(list)
    for r in records:
        if r["model_type"] != model_type or r["val_T"] not in val_Ts:
            continue
        if train_T is not None and r["train_T"] != train_T:
            continue
        out[r["seed"]].append(r["mse"])
    return out


def pooled_median(groups):
    return float(np.median([v for vals in groups.values() for v in vals]))


def seed_values(groups):
    return {s: float(np.median(v)) for s, v in groups.items()}


def sign_test(wins, n):
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def holm(ps):
    order = np.argsort(ps, kind="stable")
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def regime(records, methods, val_Ts):
    """Fixed reference and method groups of one regime and scope."""
    fixed_records = next(r for r in records.values() if r is not None)
    Ts = sorted({r["train_T"] for r in fixed_records if r["model_type"] == "fixed"})
    T_star = min(
        Ts, key=lambda T: pooled_median(by_seed(fixed_records, val_Ts, "fixed", T))
    )
    groups = {"fixed": by_seed(fixed_records, val_Ts, "fixed", T_star)}
    for key, _, _ in methods:
        if records.get(key) is not None:
            groups[key] = by_seed(records[key], val_Ts, "adaptive")
    return T_star, groups


def block(root, d, use_et):
    budget = [m for m in BUDGET if use_et or m[0] != "et_budget"]
    epochs = [m for m in EPOCHS_200 if use_et or m[0] != "et"]
    rec_b = {k: load(root, d, p) for k, p, _ in budget}
    rec_e = {k: load(root, d, p) for k, p, _ in epochs}
    out = {}
    for scope, val_Ts in SCOPES.items():
        Tb, gb = regime(rec_b, budget, val_Ts)
        Te, ge = regime(rec_e, epochs, val_Ts)
        tests = {}
        for regime_groups, keys in (
            (gb, [m[0] for m in budget]),
            (ge, [m[0] for m in epochs]),
        ):
            ref = seed_values(regime_groups["fixed"])
            for k in keys:
                if k not in regime_groups:
                    continue
                v = seed_values(regime_groups[k])
                seeds = sorted(set(v) & set(ref))
                w = sum(v[s] < ref[s] for s in seeds)
                tests[k] = {"wins": w, "n": len(seeds), "p": sign_test(w, len(seeds))}
        if "lm" in ge and "lmr" in ge:
            lm, lmr = seed_values(ge["lm"]), seed_values(ge["lmr"])
            seeds = sorted(set(lm) & set(lmr))
            w = sum(lmr[s] < lm[s] for s in seeds)
            tests["lmr_vs_lm"] = {
                "wins": w,
                "n": len(seeds),
                "p": sign_test(w, len(seeds)),
            }
        for k, p in zip(tests, holm([t["p"] for t in tests.values()])):
            tests[k]["p_holm"] = float(p)
        out[scope] = {
            "budget": (Tb, gb),
            "200": (Te, ge),
            "tests": tests,
        }
    return out, budget, epochs


def fmt(x):
    v = 1e3 * x
    return f"{v:#.3g}".rstrip(".") if v < 100 else f"{v:.0f}"


def cell(groups, key, bold):
    med = fmt(pooled_median(groups[key]))
    std = fmt(float(np.std(list(seed_values(groups[key]).values()), ddof=1)))
    return f"$\\mathbf{{{med}}}^{{\\pm {std}}}$" if bold else f"${med}^{{\\pm {std}}}$"


def mark(t):
    if t["p_holm"] < 0.01:
        return "\\textsuperscript{\\textdaggerdbl}"
    if t["p_holm"] < 0.05:
        return "\\textsuperscript{\\textdagger}"
    return ""


def rows_for(res, budget, epochs):
    rows = []
    for name, methods, header in (
        ("budget", budget, "equal budget"),
        ("200", epochs, "200 epochs"),
    ):
        rows.append(f"    \\multicolumn{{5}}{{l}}{{\\quad\\textit{{{header}}}}} \\\\")
        T1, g1 = res["T1"][name]
        Ta, ga = res["all"][name]
        best1 = min(g1, key=lambda k: pooled_median(g1[k]))
        besta = min(ga, key=lambda k: pooled_median(ga[k]))
        rows.append(
            f"    \\quad Fixed ($T^*={T1}/{Ta}$) & {cell(g1, 'fixed', best1 == 'fixed')} & -- & "
            f"{cell(ga, 'fixed', besta == 'fixed')} & -- \\\\"
        )
        for key, _, label in methods:
            if key not in ga:
                continue
            t1, ta = res["T1"]["tests"][key], res["all"]["tests"][key]
            rows.append(
                f"    \\quad {label} & {cell(g1, key, best1 == key)} & "
                f"{t1['wins']}/{t1['n']}{mark(t1)} & {cell(ga, key, besta == key)} & "
                f"{ta['wins']}/{ta['n']}{mark(ta)} \\\\"
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-et", action="store_true")
    parser.add_argument("--check", action="store_true", help="Compare, do not write")
    args = parser.parse_args()

    for name, root in SYSTEMS.items():
        path = TABLES / f"table_{name}.tex"
        lines = path.read_text().splitlines()
        start = lines.index("    Method & MSE & Wins & MSE & Wins \\\\") + 2
        end = next(i for i, line in enumerate(lines) if "\\bottomrule" in line)
        body = []
        for d, dt in DTS:
            res, budget, epochs = block(root, d, not args.no_et)
            body.append(f"    \\multicolumn{{5}}{{l}}{{$\\Delta t = {dt}$}} \\\\")
            body += rows_for(res, budget, epochs)
            body.append("    \\midrule")
        body = body[:-1]
        new = lines[:start] + body + lines[end:]
        if args.check:
            old_body = lines[start:end]
            diff = [(a, b) for a, b in zip(old_body, body) if a != b]
            print(f"{path}: {len(old_body)} vs {len(body)} rows, {len(diff)} differ")
            for a, b in diff[:6]:
                print("  -", a.strip())
                print("  +", b.strip())
        else:
            path.write_text("\n".join(new) + "\n")
            print(f"updated {path}")


if __name__ == "__main__":
    main()
