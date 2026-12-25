"""How much could any per-sample horizon choice gain? (oracle ceiling)

Uses the fixed-horizon models T = 1..max_T. For every validation start state i
and training horizon T, E[T, i] is the 10-step rollout error of the T-model
from state i (median over seeds). Policies that assign a T to each sample:

- best_single   one T for all samples (the fixed-T baseline)
- oracle        each sample gets its own best T (unattainable ceiling)
- <metric>      samples are binned into deciles of a per-sample metric and
                each bin gets its best T: the best rule that metric can support

Seeds are split in two halves: T is chosen on one half and scored on the other
(then swapped and averaged), so the minimum over noisy estimates does not
flatter the oracle. ``oracle_in_sample`` shows the uncorrected value.

Metrics: ftle (window base_T, as in LM), inst_rate (largest eigenvalue of the
symmetrized Jacobian), pred_time (linearized steps until perturbation growth
exceeds --growth), speed and norm (normalized coordinates).

Caveat: this chooses which fixed-T *model* to use per sample, a proxy for
training one model with per-sample horizons.

Usage (from repo root): .venv/bin/python -m scripts.thesis.horizon_oracle [--seeds 10]
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_horizon import config
from adaptive_horizon.dynamics.lyapunov import compute_step_tangent_maps
from scripts.thesis.ftle_baseline_predictors import features
from scripts.thesis.ftle_error_correlation import DTS, per_sample_errors

METRICS = ("ftle", "inst_rate", "pred_time", "speed", "norm")


def predictability_time(raw, system, dt, growth, max_steps):
    """Linearized steps until the fastest perturbation grows by ``growth``."""
    maps = compute_step_tangent_maps(
        raw, dt=dt, system=system, integration_dt=config.INTEGRATION_DT
    )
    n = len(maps) - max_steps + 1
    out = np.full(n, max_steps + 1, dtype=float)
    products = maps[:n].copy()
    for k in range(1, max_steps + 1):
        if k > 1:
            products = maps[k - 1 : k - 1 + n] @ products
        sigma = np.linalg.svd(products, compute_uv=False)[:, 0]
        hit = (sigma > growth) & (out > max_steps)
        out[hit] = k
    return out


def bins_of(values, n_bins=10):
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, values, side="right")


def policy_scores(E_choose, E_score, metrics):
    """Choose T on one seed half, score on the other. E: [n_T, n_samples]."""
    mean_choose = E_choose.mean(axis=1)
    best = int(np.argmin(mean_choose))
    scores = {"best_single": float(E_score[best].mean())}
    t_oracle = np.argmin(E_choose, axis=0)
    idx = np.arange(E_choose.shape[1])
    scores["oracle"] = float(E_score[t_oracle, idx].mean())
    choices = {"best_single": best}
    for name, b in metrics.items():
        t = np.empty_like(b)
        per_bin = {}
        for k in np.unique(b):
            mask = b == k
            t_k = int(np.argmin(E_choose[:, mask].mean(axis=1)))
            t[mask] = t_k
            per_bin[int(k)] = t_k
        scores[name] = float(E_score[t, idx].mean())
        choices[name] = per_bin
    return scores, choices, t_oracle


def analyse(system, d, n_seeds, eval_T, growth, max_steps):
    dt = DTS[d]
    lm = sorted(glob.glob(f"experiments/{system}/models/dt_{d}/lm_200/adaptive/*.pt"))
    base_T = torch.load(lm[0], weights_only=False, map_location="cpu")["metadata"][
        "adaptive"
    ]["base_T"]
    Ts = list(range(1, config.MAX_TRAIN_T + 1))

    halves = [[], []]
    raw = stats = None
    for T in Ts:
        paths = sorted(
            glob.glob(
                f"experiments/{system}/models/dt_{d}/fixed_200/fixed/mlp_T{T}_seed*.pt"
            )
        )[:n_seeds]
        errs = []
        for p in paths:
            e, raw = per_sample_errors(p, system, dt, eval_T)
            errs.append(e.mean(axis=1))
        if stats is None:
            stats = torch.load(paths[0], weights_only=False, map_location="cpu")[
                "metadata"
            ]["normalization_stats"]
        half = len(errs) // 2
        # Median over seeds: robust to the occasional diverged model.
        halves[0].append(np.median(errs[:half], axis=0))
        halves[1].append(np.median(errs[half:], axis=0))

    raw = raw.astype(float)
    feats = features(raw, system, stats, base_T, dt)
    feats["pred_time"] = predictability_time(raw, system, dt, growth, max_steps)
    n = min(min(len(v) for v in feats.values()), len(halves[0][0]))
    A = np.stack([h[:n] for h in halves[0]])
    B = np.stack([h[:n] for h in halves[1]])
    metric_bins = {m: bins_of(feats[m][:n]) for m in METRICS}

    s_ab, c_ab, t_ab = policy_scores(A, B, metric_bins)
    s_ba, _, t_ba = policy_scores(B, A, metric_bins)
    scores = {k: 0.5 * (s_ab[k] + s_ba[k]) for k in s_ab}
    best = scores["best_single"]
    E = 0.5 * (A + B)
    return {
        "system": system,
        "dt": dt,
        "base_T": base_T,
        "n_seeds_per_T": n_seeds,
        "best_single_T": Ts[c_ab["best_single"]],
        "scores": scores,
        "gain_vs_best_single": {k: 1 - v / best for k, v in scores.items()},
        "oracle_in_sample_gain": float(1 - E.min(axis=0).mean() / E.mean(axis=1).min()),
        "oracle_T_agreement_between_halves": float(np.mean(t_ab == t_ba)),
        "oracle_T_distribution": {
            Ts[t]: float(np.mean(t_ab == t)) for t in range(len(Ts))
        },
        "bin_choices_T": {m: {k: Ts[v] for k, v in c_ab[m].items()} for m in METRICS},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--systems", nargs="+", default=["lorenz", "rossler", "lorenz96"]
    )
    parser.add_argument("--dts", nargs="+", default=list(DTS))
    parser.add_argument(
        "--seeds", type=int, default=10, help="seeds per T (split in half)"
    )
    parser.add_argument("--eval-T", type=int, default=config.MAX_EVAL_T)
    parser.add_argument("--growth", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--out", default="experiments/analysis/horizon_oracle.json")
    args = parser.parse_args()

    results = []
    for system in args.systems:
        for d in args.dts:
            r = analyse(system, d, args.seeds, args.eval_T, args.growth, args.max_steps)
            results.append(r)
            g = r["gain_vs_best_single"]
            print(
                f"{system:9}dt={r['dt']:<5} best T={r['best_single_T']:<2} "
                f"oracle={100 * g['oracle']:+5.1f}% (in-sample {100 * r['oracle_in_sample_gain']:+5.1f}%, "
                f"T agree {r['oracle_T_agreement_between_halves']:.2f}) | "
                + " ".join(f"{m}={100 * g[m]:+5.1f}%" for m in METRICS),
                flush=True,
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
