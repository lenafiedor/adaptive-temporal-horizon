"""Rollout errors and valid prediction times (VPT) of trajectory forecasts."""

import math
from collections.abc import Iterator
from typing import Any

import torch

from adaptive_horizon import config
from adaptive_horizon.training.loss import rollout_predictions

ERROR_METRICS = ("mse", "nrmse", "smape", "physical_mse")
DEFAULT_VPT_THRESHOLDS = (0.1, 0.3, 0.5, 1.0)


@torch.no_grad()
def rollout_errors(model, loader, max_T, device) -> Iterator[dict[str, torch.Tensor]]:
    """Yield the per-sample, per-step errors ``[batch, max_T]`` of every batch."""
    stats = loader.dataset.normalization_stats
    std = torch.as_tensor(stats["std"], device=device) + 1e-8
    mean = torch.as_tensor(stats["mean"], device=device)
    # Delay-window models: score only the newly predicted observation.
    delay_window = getattr(model, "delay_window", False)
    if delay_window:
        std, mean = std[-1:], mean[-1:]
    model.eval()
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets[:, :max_T].to(device)
        predictions = rollout_predictions(model, inputs, max_T)
        if delay_window:
            predictions, targets = predictions[..., -1:], targets[..., -1:]
        # Diverged/non-finite forecasts must never appear valid again.
        squared = torch.nan_to_num(
            (predictions - targets).square().mean(dim=2), nan=math.inf
        )
        physical = torch.nan_to_num(
            ((predictions - targets) * std).square().mean(dim=2), nan=math.inf
        )
        predictions, targets = predictions * std + mean, targets * std + mean
        smape = torch.nan_to_num(
            200
            * (predictions - targets).abs()
            / (predictions.abs() + targets.abs()).clamp_min(1e-8),
            nan=200.0,
        ).mean(dim=2)
        yield {
            "mse": squared,
            "nrmse": squared.sqrt(),
            "smape": smape,
            "physical_mse": physical,
        }


def valid_prediction_steps(nrmse, threshold):
    """Steps before each rollout's NRMSE first exceeds the threshold.

    Rollouts without a crossing are censored at the rollout length.
    """
    invalid = nrmse > threshold
    steps = torch.where(invalid.any(dim=1), invalid.int().argmax(dim=1), nrmse.shape[1])
    return steps.double()


def evaluate_metrics(
    model,
    loader,
    val_Ts,
    vpt_thresholds=DEFAULT_VPT_THRESHOLDS,
    device=config.DEVICE,
):
    """Evaluate each prefix of one max(val_Ts)-step rollout per batch.

    Errors per step:
    - MSE keeps the training loss's normalized coordinates and batch averaging.
    - NRMSE is the per-sample RMSE in normalized coordinates, i.e., scaled by
      each coordinate's standard deviation over the attractor.
    - SMAPE (0-200%) uses physical coordinates, for comparison with Horizon Forcing.
    - Physical MSE is the MSE in measured units (e.g. Santa Fe laser intensity).

    A trajectory's VPT is the number of steps before its NRMSE first exceeds
    a threshold; rollouts without a crossing are censored at ``max(val_Ts)``.
    VPT is only reported for the longest prefix, where it is least censored.
    """
    max_T = int(max(val_Ts))
    sums = {name: torch.zeros(max_T, dtype=torch.float64) for name in ERROR_METRICS}
    nrmse_rows = []
    for errors in rollout_errors(model, loader, max_T, device):
        for name in ("mse", "physical_mse"):
            sums[name] += errors[name].mean(dim=0).double().cpu()
        for name in ("nrmse", "smape"):
            sums[name] += errors[name].sum(dim=0).double().cpu()
        nrmse_rows.append(errors["nrmse"].cpu())

    if not nrmse_rows:
        raise ValueError("The evaluation loader is empty")
    nrmse = torch.cat(nrmse_rows)
    curves = {
        "mse": sums["mse"] / len(nrmse_rows),
        # Error in the measured units (e.g. laser intensity); MSE x variance.
        "physical_mse": sums["physical_mse"] / len(nrmse_rows),
        "nrmse": sums["nrmse"] / len(nrmse),
        "smape": sums["smape"] / len(nrmse),
    }
    results: dict[int, dict[str, Any]] = {
        T: {name: curve[:T].mean().item() for name, curve in curves.items()}
        for T in val_Ts
    }
    vpt = {}
    for threshold in vpt_thresholds:
        steps = valid_prediction_steps(nrmse, threshold)
        vpt[str(threshold)] = {
            "median": steps.quantile(0.5).item(),
            "censored_fraction": (steps == max_T).double().mean().item(),
        }
    results[max_T]["vpt"] = vpt
    return results
