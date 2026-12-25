"""Thesis figure of example forecasts against the true trajectory (figs/forecast_example.pdf).

Lorenz-63 and Lorenz-96 at dt = 0.08, 200-epoch models: fixed T = T* (pooled), LM and ET.
Nothing is picked by eye: for each model group the seed with the median mean VPT is used, and the
start state is the validation sample on which the three models' VPTs are jointly closest to their medians.

Usage (from repo root): .venv/bin/python -m scripts.thesis.plot_forecast_example [--root experiments] [--out PATH] [--png PATH]
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib.pyplot as plt
import numpy as np
import torch

from adaptive_horizon.data.dataset import make_val_loader
from adaptive_horizon.evaluation.utils import load_model
from adaptive_horizon.training.loss import rollout_predictions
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

DT, STEPS, SHOWN, EPS = 0.08, 100, 4, 0.5  # SHOWN: Lyapunov times
# system, name, plotted coordinate, T* (pooled, 200 epochs), lambda_max
SYSTEMS = [
    ("lorenz", "Lorenz-63", "x", 6, 0.9037),
    ("lorenz96", "Lorenz-96", "x_1", 5, 1.1778),
]
STYLE = {INK: "--", VIOLET: "-", GREEN: "-"}
TRUTH = "#b9b7b0"


@torch.no_grad()
def nrmse(model, x, y):
    """Error per sample and step, and the predictions (samples, steps, dim)."""
    pred = rollout_predictions(model, x, STEPS)
    if pred.shape != y.shape:
        pred = pred.transpose(0, 1)
    return ((pred - y) ** 2).mean(dim=2).sqrt().numpy(), pred.numpy()


def vpt(err):
    over = ~(err <= EPS)  # NaN counts as exceeded
    return np.where(over.any(axis=1), over.argmax(axis=1), STEPS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "experiments")
    parser.add_argument("--out", default=str(ROOT / "thesis/figs/forecast_example.pdf"))
    parser.add_argument("--png")
    args = parser.parse_args()

    apply_rc()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(TEXT_WIDTH, 3.6),
        sharex="col",
        gridspec_kw={"height_ratios": [1.5, 1]},
    )
    for col, (system, name, coord, t_star, lam) in enumerate(SYSTEMS):
        base = args.root / system / "models" / "dt_08"
        groups = [
            (
                r"Fixed, $T = T^*_{\mathrm{all}}$",
                INK,
                sorted((base / "fixed_200/fixed").glob(f"mlp_T{t_star}_*.pt")),
            ),
            ("LM", VIOLET, sorted((base / "lm_200/adaptive").glob("*.pt"))),
            ("ET", GREEN, sorted((base / "et_200/adaptive").glob("*.pt"))),
        ]
        x = y = std = mean = None
        chosen = []
        for label, color, files in groups:
            runs = []
            for f in files:
                model, ckpt = load_model(f)
                stats = ckpt["metadata"]["normalization_stats"]
                if x is None:
                    loader = make_val_loader(
                        system, DT, STEPS, normalization_stats=stats, batch_size=4096
                    )
                    batches = [(b[0], b[1]) for b in loader]
                    x, y = (
                        torch.cat([b[0] for b in batches])[::10],
                        torch.cat([b[1] for b in batches])[::10],
                    )
                    mean, std = np.ravel(stats["mean"])[0], np.ravel(stats["std"])[0]
                err, pred = nrmse(model, x, y)
                v = vpt(err)
                runs.append(
                    (v.mean(), int(re.search(r"seed(\d+)", f.name)[1]), v, err, pred)
                )
            runs.sort(key=lambda r: r[0])
            chosen.append((label, color, *runs[(len(runs) - 1) // 2]))
        cost = sum(
            np.abs(np.log((v + 1) / (np.median(v) + 1))) for *_, v, _, _ in chosen
        )
        i = int(cost.argmin())

        t = np.arange(STEPS + 1) * DT * lam
        s = t <= SHOWN + 0.1
        truth = np.r_[x[i, 0].item(), y[i, :, 0].numpy()] * std + mean
        top, bottom = axes[:, col]
        style_axes(top), style_axes(bottom)
        top.plot(t[s], truth[s], color=TRUTH, lw=3, label="True trajectory")
        for label, color, avg, seed, v, err, pred in chosen:
            path = np.r_[x[i, 0].item(), pred[i, :, 0]] * std + mean
            top.plot(t[s], path[s], color=color, lw=1.1, ls=STYLE[color], label=label)
            bottom.plot(t[s], np.r_[0, err[i]][s], color=color, lw=1.1, ls=STYLE[color])
            print(
                f"{system} {label}: seed {seed}, mean VPT {avg:.1f} steps ({avg * DT * lam:.2f} LT), median {np.median(v):.0f}, "
                f"shown sample {v[i]} steps ({v[i] * DT * lam:.2f} LT)"
            )
        print(f"{system}: sample {i * 10}, cost {cost[i]:.3f}")
        margin = 0.12 * np.ptp(truth[s])
        top.set_ylim(truth[s].min() - margin, truth[s].max() + margin)
        bottom.axhline(EPS, color=MUTED, lw=0.8, ls=":")
        if col == 0:
            bottom.text(
                0.05, EPS + 0.07, r"$\epsilon = 0.5$", fontsize=6.5, color=INK_2
            )
        bottom.set_ylim(0, 2.5)
        bottom.set_xlim(0, SHOWN)
        top.set_title(f"({'ab'[col]}) {name}", fontsize=8, color=INK, loc="left")
        top.set_ylabel(f"${coord}$", fontsize=7.5, color=INK_2)
        bottom.set_xlabel("Lyapunov times", fontsize=7.5, color=INK_2)
    axes[1, 0].set_ylabel("NRMSE", fontsize=7.5, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=170)


if __name__ == "__main__":
    main()
