import argparse
import math
from pathlib import Path
from time import perf_counter

import torch

from adaptive_horizon import config
from adaptive_horizon.config import resolve_burn_in_steps
from adaptive_horizon.data.dataset import make_val_loader
from adaptive_horizon.data.santafe import SANTAFE, load_santafe
from adaptive_horizon.dynamics.fsle import fsle_tolerance
from adaptive_horizon.dynamics.systems import SYSTEM_CHOICES, get_system
from adaptive_horizon.training.loss import (
    adaptive_batch_loss,
    adaptive_validation_loss,
    batch_loss,
    compute_g_T,
    error_truncated_batch_loss,
    error_truncated_validation_loss,
    lle_weighted_batch_loss,
    lle_weighted_validation_loss,
    validation_loss,
)
from adaptive_horizon.training.methods import (
    ADAPTIVE_METHOD_CHOICES,
    ERROR_TRUNCATED,
    LINEAR_SCHEDULER,
    LYAPUNOV_MEAN,
    LYAPUNOV_METHODS,
    SCHEDULED_METHODS,
    VALIDATION_SEARCH,
    WEIGHTED_LOSS,
    takes_max_T,
)
from adaptive_horizon.training.schedules import HorizonScheduler
from adaptive_horizon.training.setup import (
    create_model_and_loaders,
    rollout_step_flops,
)
from adaptive_horizon.training.utils import (
    fixed_sweep_rollout_steps,
    get_existing_adaptive_model_seeds,
    get_existing_fixed_model_seeds,
    get_train_Ts,
    resolve_dirs,
    save_model,
)
from adaptive_horizon.visualization.plotting import (
    plot_gradient_history,
    plot_gradients_histogram,
    save_losses,
)


def padded_mean_loss(losses_by_seed):
    max_len = max(len(losses) for losses in losses_by_seed)
    padded = torch.full((len(losses_by_seed), max_len), float("nan"))
    for idx, losses in enumerate(losses_by_seed):
        padded[idx, : len(losses)] = torch.tensor(losses, dtype=torch.float32)
    return torch.nanmean(padded, dim=0)


def clone_model_state_dict(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


class HorizonSelector:
    """Selects a checkpoint among schedule boundaries, preferring larger T.

    The chosen checkpoint has the largest T whose loss is within ``tolerance``
    (relative) of the best loss; ties at that T go to the lowest loss.
    Validation search adds one candidate per T (the end of its curriculum
    stage), so no T is favoured by extra stages of training.
    """

    def __init__(self, tolerance=config.VS_TOLERANCE):
        self.tolerance = tolerance
        self.candidates = []
        self.selected = None
        self.best_loss = None

    def add(self, model, loss, T, epoch):
        self.candidates.append(
            {
                "state": clone_model_state_dict(model),
                "loss": float(loss),
                "T": int(T),
                "epoch": epoch,
            }
        )

    def select(self):
        if not self.candidates:
            return None
        best_loss = min(c["loss"] for c in self.candidates)
        threshold = best_loss * (1.0 + self.tolerance)
        eligible = [c for c in self.candidates if c["loss"] <= threshold]
        self.selected = max(eligible, key=lambda c: (c["T"], -c["loss"]))
        self.best_loss = best_loss
        return self.selected

    def restore(self, model):
        """Load the selected state into ``model``; returns whether one exists."""
        if self.select() is None:
            return False
        model.load_state_dict(self.selected["state"])
        return True


def method_batch_loss(
    model, inputs, targets, extra, adaptive, adaptive_method, current_T, dt
):
    """Training loss for one batch under the selected (adaptive) method."""
    if not adaptive:
        return batch_loss(model, inputs, targets, current_T)
    if adaptive_method in LYAPUNOV_METHODS:
        return adaptive_batch_loss(model, inputs, targets, *extra)
    if adaptive_method == WEIGHTED_LOSS:
        return lle_weighted_batch_loss(model, inputs, targets, *extra, dt=dt)
    if adaptive_method in SCHEDULED_METHODS:
        return batch_loss(model, inputs, targets[:, :current_T], current_T)
    if adaptive_method == ERROR_TRUNCATED:
        return error_truncated_batch_loss(
            model,
            inputs,
            targets,
            config.TRUNCATION_TOLERANCE,
            return_horizon=True,
            growth=config.TRUNCATION_GROWTH,
        )
    raise ValueError(f"Unsupported adaptive method: {adaptive_method}")


def method_rollout_length(targets, extra, adaptive, adaptive_method, current_T):
    """Number of autoregressive model steps one training batch rolls out."""
    if adaptive and adaptive_method in LYAPUNOV_METHODS:
        return int(extra[0].max().item())
    if adaptive and adaptive_method in (WEIGHTED_LOSS, ERROR_TRUNCATED):
        # Upper bound for error-truncated: the rollout may stop early.
        return targets.shape[1]
    return current_T


def method_validation_loss(model, val_loader, T, adaptive, adaptive_method, dt, device):
    """Validation loss matching the training objective of the selected method."""
    if not adaptive:
        return validation_loss(model, val_loader, T, device)
    if adaptive_method in LYAPUNOV_METHODS:
        return adaptive_validation_loss(model, val_loader, device)
    if adaptive_method == WEIGHTED_LOSS:
        return lle_weighted_validation_loss(model, val_loader, dt=dt, device=device)
    if adaptive_method in SCHEDULED_METHODS:
        return validation_loss(model, val_loader, 1, device)
    if adaptive_method == ERROR_TRUNCATED:
        return error_truncated_validation_loss(
            model,
            val_loader,
            config.TRUNCATION_TOLERANCE,
            device,
            growth=config.TRUNCATION_GROWTH,
        )
    raise ValueError(f"Unsupported adaptive method: {adaptive_method}")


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    device=config.DEVICE,
    T=None,
    adaptive=False,
    adaptive_method=LYAPUNOV_MEAN,
    dt=config.DT,
    debug=False,
    save_dir=None,
    metadata=None,
    max_rollout_steps=None,
    system_name=config.DEFAULT_SYSTEM,
):
    """
    Train model with fixed temporal horizon T.

    Args:
        model: MLP model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        optimizer: PyTorch optimizer
        epochs: Total epochs
        device: CPU or GPU
        T: Temporal horizon (only if non-adaptive)
        adaptive: Whether to use the adaptive temporal horizon
        adaptive_method: Adaptive training method
        dt: Time step used by adaptive predictability weights
        debug: Whether to save g(T) histograms during training
        save_dir: Directory to save gradient histograms
        metadata: Optional checkpoint metadata to update with adaptive schedules
        max_rollout_steps: Optional training compute budget in rollout steps
            (samples x autoregressive steps per training batch). Every method
            uses the same model, so this is proportional to training FLOPs.

    Returns:
        losses: List of training_results losses
        val_losses: List of validation losses
    """
    train_losses = []
    val_losses = []
    gradient_history = []
    select_best_epoch = system_name == SANTAFE and not (
        adaptive and adaptive_method == VALIDATION_SEARCH
    )
    best_epoch = {"loss": math.inf, "epoch": None, "state": None}
    wall_time_start = perf_counter()
    rollout_steps = 0
    out_of_steps = False
    if max_rollout_steps is not None and metadata is not None:
        metadata["rollout_steps_budget"] = int(max_rollout_steps)

    scheduled = adaptive and adaptive_method in SCHEDULED_METHODS
    validation_search = adaptive and adaptive_method == VALIDATION_SEARCH
    selecting = validation_search
    selection_epochs = None
    selector = HorizonSelector()
    if scheduled:
        horizon_scheduler = (
            HorizonScheduler.stall(T)
            if validation_search
            else HorizonScheduler.fixed(T, epochs)
        )

    if metadata is not None and scheduled:
        metadata["schedule"] = {
            "type": "stall_then_selected_T" if validation_search else "fixed",
            "max_T": T,
            **horizon_scheduler.describe(),
        }
    if metadata is not None and validation_search:
        metadata["selection"] = {
            "metric": f"validation_loss_T1-{config.MAX_EVAL_T}",
            "tolerance": selector.tolerance,
        }

    if debug:
        if save_dir is None:
            save_dir = config.system_path(config.LOSS_DIR, system_name)
        save_dir.mkdir(parents=True, exist_ok=True)
        debug_loader = make_val_loader(
            system_name,
            dt,
            config.MAX_EVAL_T,
            normalization_stats=getattr(model, "normalization_stats", None),
            batch_size=1,
            observed_data=(
                load_santafe(config.SANTAFE_DATA_PATH, config.MAX_EVAL_T)
                if system_name == SANTAFE
                else None
            ),
        )
        debug_T_vals = [2, 4, 6, 8, 10]

    effective_T_history = []
    epoch = 0
    final_T = None
    while epoch < epochs:
        model.train()
        epoch_loss = 0.0
        epoch_horizon = 0.0
        num_batches = 0
        current_T = horizon_scheduler.T if scheduled else T
        final_T = current_T

        for batch in train_loader:
            inputs, targets, *extra = [tensor.to(device) for tensor in batch]
            batch_steps = inputs.shape[0] * method_rollout_length(
                targets, extra, adaptive, adaptive_method, current_T
            )
            if (
                max_rollout_steps is not None
                and rollout_steps + batch_steps > max_rollout_steps
            ):
                out_of_steps = True
                break
            rollout_steps += batch_steps
            num_batches += 1
            optimizer.zero_grad()
            loss = method_batch_loss(
                model, inputs, targets, extra, adaptive, adaptive_method, current_T, dt
            )
            if isinstance(loss, tuple):
                loss, batch_horizon = loss
                epoch_horizon += batch_horizon
            loss.backward()
            optimizer.step()
            if scheduled:
                with torch.no_grad():
                    loss = batch_loss(model, inputs, targets[:, :1], 1)
            epoch_loss += loss.item()

        if num_batches == 0:
            print(
                f"\tStopping before epoch {epoch + 1}: "
                f"rollout-step budget {max_rollout_steps} reached"
            )
            break
        avg_loss = epoch_loss / num_batches
        train_losses.append(avg_loss)
        if adaptive and adaptive_method == ERROR_TRUNCATED:
            effective_T_history.append(epoch_horizon / num_batches)

        val_loss = method_validation_loss(
            model, val_loader, T, adaptive, adaptive_method, dt, device
        )
        val_losses.append(val_loss)
        if select_best_epoch and val_loss < best_epoch["loss"]:
            best_epoch.update(
                loss=float(val_loss),
                epoch=epoch + 1,
                state=clone_model_state_dict(model),
            )

        if scheduled and (selecting or not validation_search):
            selection_loss = (
                validation_loss(model, val_loader, config.MAX_EVAL_T, device)
                if selecting
                else None
            )
            training_ends = out_of_steps or epoch + 1 >= epochs
            stage_ended = horizon_scheduler.step(
                selection_loss, force_boundary=training_ends
            )
            if stage_ended and selecting:
                score = horizon_scheduler.stage_score
                selector.add(model, score, current_T, epoch + 1)
                print(
                    f"\tStage end at epoch {epoch + 1}, T={current_T}: "
                    f"T=1..{config.MAX_EVAL_T} MSE={score:.6f}"
                )
                if current_T == T or training_ends:
                    selector.restore(model)
                    selecting = False
                    selection_epochs = epoch + 1
                    final_T = horizon_scheduler.T = selector.selected["T"]
                    print(
                        f"\tValidation search selected T={final_T} from epoch "
                        f"{selector.selected['epoch']} "
                        f"(T=1..{config.MAX_EVAL_T} MSE="
                        f"{selector.selected['loss']:.6f}, "
                        f"best={selector.best_loss:.6f})"
                    )
            if horizon_scheduler.T != current_T and not training_ends:
                print(
                    f"\tAfter epoch {epoch + 1}/{epochs}, updating T: "
                    f"{current_T} -> {horizon_scheduler.T}"
                )

        if (epoch + 1) % 10 == 0:
            horizon_note = (
                f", mean effective T: {effective_T_history[-1]:.2f}"
                if effective_T_history
                else ""
            )
            print(
                f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_loss:.6f}, "
                f"Val Loss: {val_loss:.6f}{horizon_note}"
            )
            if debug:
                gradients = compute_g_T(
                    model, debug_loader, debug_T_vals, device=device, per_batch=True
                )
                gradient_history.append((epoch, gradients))
                plot_gradients_histogram(gradients, save_dir, epoch, T, dt, adaptive)

        if out_of_steps:
            print(
                f"\tStopping after epoch {epoch + 1}: "
                f"rollout-step budget {max_rollout_steps} reached"
            )
            epoch += 1
            break
        epoch += 1

    if select_best_epoch and best_epoch["state"] is not None:
        model.load_state_dict(best_epoch["state"])
        if metadata is not None:
            metadata["validation_selection"] = {
                "selected_epoch": best_epoch["epoch"],
                "selected_loss": best_epoch["loss"],
            }

    if debug:
        plot_gradient_history(gradient_history, save_dir, T, dt, adaptive)

    if metadata is not None:
        metadata["wall_time_seconds"] = float(perf_counter() - wall_time_start)
        metadata["epochs_ran"] = len(train_losses)
        metadata["rollout_steps"] = rollout_steps
        if effective_T_history:
            metadata["adaptive"]["effective_T_per_epoch"] = effective_T_history
        if validation_search:
            selected = selector.selected or {}
            metadata["selection"].update(
                {
                    "selected_T": selected.get("T"),
                    "selected_epoch": selected.get("epoch"),
                    "selected_loss": selected.get("loss"),
                    "best_loss": selector.best_loss,
                    "candidates": [
                        {k: c[k] for k in ("T", "epoch", "loss")}
                        for c in selector.candidates
                    ],
                    "selection_epochs": selection_epochs,
                    "epochs_ran": len(train_losses),
                    "final_T": final_T,
                }
            )
        if max_rollout_steps is not None:
            metadata["rollout_steps_budget_result"] = {
                "epochs_ran": len(train_losses),
                "stopped_by_rollout_steps": out_of_steps,
            }

    return train_losses, val_losses


class BudgetExceededError(ValueError):
    """A method's precomputation costs more than the whole training budget."""


def charge_score_cost(rollout_steps_budget, budget_metadata, score_flops, system):
    """Deduct the predictability-score (FTLE) cost from a rollout-step budget."""
    step_flops = rollout_step_flops(system)
    score_steps = math.ceil(score_flops / step_flops)
    remaining = rollout_steps_budget - score_steps
    if remaining <= 0:
        raise BudgetExceededError(
            f"The FTLE scores cost {score_steps} rollout steps, more than the "
            f"fixed-sweep budget of {rollout_steps_budget}; raise --epochs-per-T "
            "or --max-T"
        )
    print(
        f"Adaptive budget: {rollout_steps_budget} rollout steps of the fixed "
        f"sweep - {score_steps} for the FTLE scores "
        f"({100 * score_steps / rollout_steps_budget:.2f}%) = {remaining}"
    )
    budget_metadata = {
        **(budget_metadata or {}),
        "fixed_sweep_rollout_steps": rollout_steps_budget,
        "rollout_step_flops": step_flops,
        "ftle_flops": score_flops,
        "ftle_rollout_steps": score_steps,
        "ftle_fraction_of_budget": score_steps / rollout_steps_budget,
    }
    return remaining, budget_metadata


def train_single_model(
    seed,
    epochs,
    device,
    model_save_dir,
    loss_save_dir=None,
    dt=config.DT,
    T=None,
    adaptive=False,
    adaptive_method=LYAPUNOV_MEAN,
    optimizer_name=config.OPTIMIZER,
    batch_size=config.BATCH_SIZE,
    debug=False,
    max_rollout_steps=None,
    budget_metadata=None,
    system_name=config.DEFAULT_SYSTEM,
    base_T=None,
    random_horizons=False,
    invert_horizons=False,
):
    model, train_loader, val_loader, optimizer, mlp_config, metadata = (
        create_model_and_loaders(
            seed,
            adaptive,
            device,
            dt,
            (
                T
                if not adaptive
                or takes_max_T(adaptive_method)
                or adaptive_method in LYAPUNOV_METHODS
                else None
            ),
            adaptive_method,
            optimizer_name,
            batch_size,
            debug,
            system_name,
            base_T=base_T,
            random_horizons=random_horizons,
            invert_horizons=invert_horizons,
        )
    )
    metadata["epochs_requested"] = epochs if math.isfinite(epochs) else None
    if (
        adaptive
        and max_rollout_steps is not None
        and adaptive_method in (*LYAPUNOV_METHODS, WEIGHTED_LOSS)
    ):
        max_rollout_steps, budget_metadata = charge_score_cost(
            max_rollout_steps,
            budget_metadata,
            train_loader.dataset.score_flops,
            system_name,
        )
    if adaptive:
        if budget_metadata is not None:
            metadata["budget"] = budget_metadata
        if adaptive_method in (*SCHEDULED_METHODS, WEIGHTED_LOSS, ERROR_TRUNCATED):
            T = metadata["adaptive"]["T_max"]
        else:
            T = None

    train_losses, val_losses = train(
        model,
        train_loader,
        val_loader,
        optimizer,
        epochs=epochs,
        device=device,
        T=T,
        adaptive=adaptive,
        adaptive_method=adaptive_method,
        dt=dt,
        debug=debug,
        save_dir=loss_save_dir,
        metadata=metadata,
        max_rollout_steps=max_rollout_steps,
        system_name=system_name,
    )

    model_path = save_model(
        model,
        mlp_config,
        seed,
        save_dir=model_save_dir,
        T=T,
        adaptive=adaptive,
        metadata=metadata,
        adaptive_method=adaptive_method if adaptive else None,
        random_horizons=random_horizons,
        invert_horizons=invert_horizons,
    )
    if debug:
        save_losses(
            torch.tensor(train_losses, dtype=torch.float32),
            torch.tensor(val_losses, dtype=torch.float32),
            loss_save_dir,
            T=T,
            adaptive=adaptive,
        )

    return train_losses, val_losses, model_path


def train_fixed_models(
    train_Ts,
    n_seeds,
    epochs,
    device,
    model_save_dir,
    loss_save_dir=None,
    dt=config.DT,
    optimizer_name=config.OPTIMIZER,
    batch_size=config.BATCH_SIZE,
    append=False,
    debug=False,
    system_name=config.DEFAULT_SYSTEM,
    first_seed=0,
):
    if debug and loss_save_dir is None:
        loss_save_dir = config.system_path(config.LOSS_DIR, system_name)
        loss_save_dir.mkdir(parents=True, exist_ok=True)

    seed_range = range(first_seed, n_seeds)
    existing_model_seeds = (
        get_existing_fixed_model_seeds(model_save_dir) if append else {}
    )
    missing_seeds_by_T = {
        T: [
            seed
            for seed in seed_range
            if seed not in existing_model_seeds.get(T, set())
        ]
        for T in train_Ts
    }

    skipped_Ts = [
        T for T, missing_seeds in missing_seeds_by_T.items() if not missing_seeds
    ]
    if skipped_Ts:
        print(f"Skipping fixed T values with all seeds present: {skipped_Ts}")

    train_Ts = [T for T in train_Ts if missing_seeds_by_T[T]]
    if not train_Ts:
        print("No new fixed-horizon models to train")
        return

    for T in train_Ts:
        print(f"\n{'=' * 50}")
        print(f"Training models for T={T}")
        print(f"{'=' * 50}")

        train_losses = []
        val_losses = []

        missing_seeds = missing_seeds_by_T[T]
        if append and existing_model_seeds.get(T):
            existing_seeds = sorted(existing_model_seeds[T])
            print(f"Existing seeds for T={T}: {existing_seeds}")
            print(f"Training missing seeds for T={T}: {missing_seeds}")

        for seed in missing_seeds:
            print(f"\n--- Seed {seed} ---")
            train_loss, val_loss, _ = train_single_model(
                seed,
                epochs,
                device,
                model_save_dir,
                loss_save_dir,
                dt=dt,
                T=T,
                optimizer_name=optimizer_name,
                batch_size=batch_size,
                debug=debug,
                system_name=system_name,
            )
            train_losses.append(train_loss)
            val_losses.append(val_loss)

        if debug:
            save_losses(
                torch.tensor(train_losses, dtype=torch.float32).mean(dim=0),
                torch.tensor(val_losses, dtype=torch.float32).mean(dim=0),
                save_dir=loss_save_dir,
                T=T,
            )


def train_adaptive_models(
    n_seeds,
    epochs,
    device,
    model_save_dir,
    loss_save_dir=None,
    dt=config.DT,
    optimizer_name=config.OPTIMIZER,
    batch_size=config.BATCH_SIZE,
    adaptive_method=LYAPUNOV_MEAN,
    max_T=config.MAX_TRAIN_T,
    append=False,
    debug=False,
    max_rollout_steps=None,
    budget_metadata=None,
    system_name=config.DEFAULT_SYSTEM,
    base_T=None,
    random_horizons=False,
    invert_horizons=False,
    first_seed=0,
):
    if debug and loss_save_dir is None:
        loss_save_dir = config.system_path(config.LOSS_DIR, system_name)
        loss_save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 50}")
    horizons_label = (", inverted" if invert_horizons else "") + (
        ", random horizons" if random_horizons else ""
    )
    print(f"Training adaptive models ({adaptive_method}{horizons_label})")
    print(f"{'=' * 50}")

    train_losses = []
    val_losses = []

    seed_range = range(first_seed, n_seeds)
    existing_seeds = (
        get_existing_adaptive_model_seeds(
            model_save_dir, adaptive_method, random_horizons, invert_horizons
        )
        if append
        else set()
    )
    missing_seeds = [seed for seed in seed_range if seed not in existing_seeds]

    if append and existing_seeds:
        print(f"Existing adaptive seeds: {sorted(existing_seeds)}")
    if not missing_seeds:
        print("No new adaptive models to train")
        return
    if append:
        print(f"Training missing adaptive seeds: {missing_seeds}")

    for seed in missing_seeds:
        print(f"\n--- Adaptive Seed {seed} ---")
        train_loss, val_loss, _ = train_single_model(
            seed,
            epochs,
            device,
            model_save_dir,
            loss_save_dir,
            dt,
            T=(
                max_T
                if takes_max_T(adaptive_method) or adaptive_method in LYAPUNOV_METHODS
                else None
            ),
            adaptive=True,
            adaptive_method=adaptive_method,
            optimizer_name=optimizer_name,
            batch_size=batch_size,
            debug=debug,
            max_rollout_steps=max_rollout_steps,
            budget_metadata=budget_metadata,
            system_name=system_name,
            base_T=base_T,
            random_horizons=random_horizons,
            invert_horizons=invert_horizons,
        )
        train_losses.append(train_loss)
        val_losses.append(val_loss)

    if debug:
        save_losses(
            padded_mean_loss(train_losses),
            padded_mean_loss(val_losses),
            save_dir=loss_save_dir,
            adaptive=True,
        )


def main():
    """Train; skip the adaptive models if their budget cannot be met."""
    try:
        train_from_args()
    except BudgetExceededError as error:
        print(f"\nSkipped, no adaptive model trained: {error}")


def train_from_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=config.EPOCHS,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--budget-based",
        action="store_true",
        help="Train fixed and adaptive models under the same budget",
    )
    parser.add_argument(
        "--epochs-per-T",
        type=int,
        default=20,
        help="Budget mode epochs for each fixed horizon",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Train a single model; combine with --adaptive for adaptive training",
    )
    parser.add_argument(
        "-T",
        type=int,
        default=1,
        help="Training horizon for fixed --single mode",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--fixed", "-f", action="store_true", help="Train only fixed T models"
    )
    mode_group.add_argument(
        "--adaptive", "-a", action="store_true", help="Train only adaptive models"
    )
    parser.add_argument(
        "--method",
        choices=ADAPTIVE_METHOD_CHOICES,
        default=None,
        help="Adaptive method",
    )
    parser.add_argument(
        "--base-T",
        type=int,
        default=None,
        help="Override the Lyapunov-based center horizon (1..config.MAX_TRAIN_T)",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help=(
            "Lyapunov-mean ablation: randomly permute the FTLE-based horizons "
            "across samples (same base T and spread, no FTLE -> T mapping)"
        ),
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help=(
            "Lyapunov-mean variant: give unstable (high-FTLE) samples longer "
            "horizons instead of shorter ones; with --random, permute the "
            "inverted horizons (matched control)"
        ),
    )
    parser.add_argument(
        "--first-seed",
        type=int,
        default=0,
        help=(
            "Train seeds first_seed..n_seeds-1 only, so seed "
            "ranges can run as parallel jobs in one output directory"
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help=(
            "error-truncated: per-sample RMSE (normalized) at which the rollout "
            f"loss stops (default {config.TRUNCATION_TOLERANCE} from config.toml)"
        ),
    )
    parser.add_argument(
        "--tolerance-from-fsle",
        action="store_true",
        help=("error-truncated: set the tolerance to the FSLE knee of the system"),
    )
    parser.add_argument(
        "--growth",
        type=float,
        default=None,
        help=(
            "error-truncated, scale-free: stop once the RMSE exceeds this many "
            "times the batch-median one-step RMSE (replaces --tolerance)"
        ),
    )
    parser.add_argument(
        "--spread",
        type=int,
        default=None,
        help=(
            "Lyapunov-mean horizon spread: T ranges over base_T +- this value "
            f"(default {config.SPREAD} from config.toml)"
        ),
    )
    parser.add_argument(
        "--max-T",
        type=int,
        default=config.MAX_TRAIN_T,
        help=(
            "Train fixed-horizon models for T from 1 to this value; "
            "also caps lyapunov-mean horizons"
        ),
    )
    parser.add_argument(
        "--Ts",
        type=int,
        nargs="+",
        default=None,
        help="Fixed mode: train only these horizons instead of 1..max_T",
    )
    parser.add_argument(
        "--n-seeds", "-s", type=int, default=config.NUM_SEEDS, help="Number of seeds"
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help=f"Model prediction step (default {config.DT}; Santa Fe: 1 sample)",
    )
    parser.add_argument(
        "--system",
        choices=(*SYSTEM_CHOICES, SANTAFE),
        default=config.DEFAULT_SYSTEM,
        help="Dynamical system to train on",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help=f"Local Santa Fe intensity recording (required for --system {SANTAFE})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help="Batch size for training and validation loaders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save models to; existing directories are reused and missing models are appended",
    )
    arch_group = parser.add_mutually_exclusive_group()
    arch_group.add_argument(
        "--layer-widths",
        type=int,
        nargs="+",
        default=None,
        help=f"Hidden block widths (default {config.LAYER_WIDTHS})",
    )
    arch_group.add_argument(
        "--small",
        action="store_true",
        help=f"Use the reduced architecture {config.SMALL_LAYER_WIDTHS}",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug training losses, adaptive dataset T values and Lyapunov exponents",
    )

    args = parser.parse_args()
    if args.small:
        config.LAYER_WIDTHS = list(config.SMALL_LAYER_WIDTHS)
    elif args.layer_widths is not None:
        config.LAYER_WIDTHS = list(args.layer_widths)
    train_Ts = get_train_Ts(args.max_T)
    if args.Ts is not None:
        if any(T < 1 for T in args.Ts):
            parser.error("--Ts values must be at least 1")
        train_Ts = sorted(set(args.Ts))
    observed = args.system == SANTAFE
    if args.dt is None:
        args.dt = 1.0 if observed else config.DT
    if observed:
        if args.dt != 1:
            parser.error("Santa Fe --dt must be 1 (one recorded sample)")
        if args.data_path is None:
            parser.error(f"--system {SANTAFE} requires --data-path")
        config.SANTAFE_DATA_PATH = args.data_path
        observed_train_len = len(
            load_santafe(args.data_path, max(args.max_T, args.T, config.MAX_EVAL_T))[
                "trajectories"
            ]["train"]
        )
        system = None
    else:
        if args.data_path is not None:
            parser.error(f"--data-path is only supported for --system {SANTAFE}")
        observed_train_len = None
        system = get_system(args.system)
    if args.method is None:
        train_fixed = args.fixed or not args.adaptive
        train_adaptive = args.adaptive or not args.fixed
        adaptive_method = LINEAR_SCHEDULER
    else:
        train_fixed = False
        train_adaptive = True
        adaptive_method = args.method

    if args.base_T is not None:
        if not train_adaptive or adaptive_method not in (
            *LYAPUNOV_METHODS,
            WEIGHTED_LOSS,
        ):
            parser.error("--base-T requires --method lyapunov-mean or weighted-loss")
        if not 1 <= args.base_T <= config.MAX_TRAIN_T:
            parser.error(f"--base-T must be between 1 and {config.MAX_TRAIN_T}")

    if args.random and (not train_adaptive or adaptive_method not in LYAPUNOV_METHODS):
        parser.error("--random requires --method lyapunov-mean")

    if args.invert and (not train_adaptive or adaptive_method not in LYAPUNOV_METHODS):
        parser.error("--invert requires --method lyapunov-mean")

    if not 0 <= args.first_seed < args.n_seeds:
        parser.error("--first-seed must be in [0, n_seeds)")

    if args.tolerance is not None:
        if not train_adaptive or adaptive_method != ERROR_TRUNCATED:
            parser.error("--tolerance requires --method error-truncated")
        if args.tolerance <= 0:
            parser.error("--tolerance must be positive")
        config.TRUNCATION_TOLERANCE = args.tolerance

    fsle_info = None
    if args.tolerance_from_fsle:
        if not train_adaptive or adaptive_method != ERROR_TRUNCATED:
            parser.error("--tolerance-from-fsle requires --method error-truncated")
        if args.tolerance is not None or args.growth is not None:
            parser.error("--tolerance-from-fsle excludes --tolerance and --growth")
        fsle_info = fsle_tolerance(args.system, args.dt)
        config.TRUNCATION_TOLERANCE = fsle_info["tolerance"]
        config.TRUNCATION_FSLE = fsle_info
        print(
            f"Tolerance from FSLE: {fsle_info['tolerance']:.3f} "
            f"({fsle_info['source']}, knee={fsle_info['knee']}, "
            f"cost {fsle_info['flops']:.3g} FLOPs)"
        )

    if args.growth is not None:
        if not train_adaptive or adaptive_method != ERROR_TRUNCATED:
            parser.error("--growth requires --method error-truncated")
        if args.tolerance is not None:
            parser.error("--growth and --tolerance are mutually exclusive")
        if args.growth <= 1:
            parser.error("--growth must be greater than 1")
        config.TRUNCATION_GROWTH = args.growth

    if args.spread is not None:
        if not train_adaptive or adaptive_method not in LYAPUNOV_METHODS:
            parser.error("--spread requires --method lyapunov-mean")
        if args.spread < 0:
            parser.error("--spread must be non-negative")
        config.SPREAD = args.spread

    device = "cuda" if torch.cuda.is_available() else config.DEVICE
    print(f"\nUsing device: {device}")
    if system is None:
        print(f"Dataset: Santa Fe laser ({args.data_path})")
        print(f"Prediction step: {args.dt:g} recorded sample")
    else:
        print(f"Dynamical system: {system.label}")
        print(f"Prediction step: {args.dt}")
        print(f"Integration step: {config.INTEGRATION_DT}")
        print(
            f"Burn-in: {resolve_burn_in_steps(args.dt)} steps "
            f"({config.BURN_IN_TIME:g} time units)"
        )
    print(f"Layer widths: {config.LAYER_WIDTHS}")
    print(f"Batch size: {args.batch_size}")
    print(f"Optimizer: {config.OPTIMIZER}")

    model_root, fixed_dir, adaptive_dir, loss_dir, append = resolve_dirs(
        args.dt,
        args.T if args.single and not train_adaptive else args.max_T,
        args.debug,
        args.budget_based,
        args.system,
        args.output_dir,
    )

    if args.single:
        print(f"\n{'=' * 50}")
        if train_adaptive:
            print("Training single adaptive model")
        else:
            print(f"Training single model for T={args.T}")
        print(f"{'=' * 50}")
        train_single_model(
            seed=0,
            epochs=args.epochs,
            device=device,
            model_save_dir=adaptive_dir if train_adaptive else fixed_dir,
            loss_save_dir=loss_dir,
            dt=args.dt,
            T=(
                (args.max_T if takes_max_T(adaptive_method) else None)
                if train_adaptive
                else args.T
            ),
            adaptive=train_adaptive,
            adaptive_method=adaptive_method,
            base_T=args.base_T,
            random_horizons=args.random,
            invert_horizons=args.invert,
            batch_size=args.batch_size,
            debug=args.debug,
            system_name=args.system,
        )
    else:
        if train_fixed:
            train_fixed_models(
                train_Ts,
                args.n_seeds,
                args.epochs_per_T if args.budget_based else args.epochs,
                device,
                fixed_dir,
                loss_dir,
                dt=args.dt,
                batch_size=args.batch_size,
                append=append,
                debug=args.debug,
                system_name=args.system,
                first_seed=args.first_seed,
            )
        if train_adaptive:
            rollout_steps_budget = None
            budget_metadata = None
            adaptive_epochs = (
                args.epochs_per_T * args.max_T if args.budget_based else args.epochs
            )
            if args.budget_based and adaptive_method == ERROR_TRUNCATED:
                sweep_steps = fixed_sweep_rollout_steps(
                    args.max_T, args.epochs_per_T, train_len=observed_train_len
                )
                step_flops = rollout_step_flops(args.system)
                fsle_steps = (
                    math.ceil(fsle_info["flops"] / step_flops) if fsle_info else 0
                )
                rollout_steps_budget = sweep_steps - fsle_steps
                if rollout_steps_budget <= 0:
                    raise BudgetExceededError(
                        f"The FSLE costs {fsle_steps} rollout steps, more than the "
                        f"fixed-sweep budget of {sweep_steps}; raise --epochs-per-T "
                        "or --max-T, or pass --tolerance/--growth"
                    )
                budget_metadata = {
                    "unit": "rollout_steps",
                    "max_T": args.max_T,
                    "epochs_per_T": args.epochs_per_T,
                    "max_epochs": adaptive_epochs,
                    "fixed_sweep_rollout_steps": sweep_steps,
                    "rollout_step_flops": step_flops,
                    "fsle_flops": fsle_info["flops"] if fsle_info else 0,
                    "fsle_rollout_steps": fsle_steps,
                    "fsle_fraction_of_budget": fsle_steps / sweep_steps,
                }
                print(
                    f"Error-truncated budget: {sweep_steps} rollout steps of the "
                    f"fixed sweep - {fsle_steps} for the FSLE "
                    f"({100 * fsle_steps / sweep_steps:.2f}%) = "
                    f"{rollout_steps_budget}, at most {adaptive_epochs} epochs"
                )
            elif args.budget_based and adaptive_method in (
                *LYAPUNOV_METHODS,
                WEIGHTED_LOSS,
                VALIDATION_SEARCH,
            ):
                rollout_steps_budget = fixed_sweep_rollout_steps(
                    args.max_T, args.epochs_per_T, train_len=observed_train_len
                )
                adaptive_epochs = math.inf
                budget_metadata = {
                    "unit": "rollout_steps",
                    "max_T": args.max_T,
                    "epochs_per_T": args.epochs_per_T,
                    "max_epochs": None,
                }
                print(
                    f"Adaptive rollout-step budget from fixed sweep: "
                    f"{rollout_steps_budget}"
                )
            train_adaptive_models(
                args.n_seeds,
                adaptive_epochs,
                device,
                adaptive_dir,
                loss_dir,
                dt=args.dt,
                batch_size=args.batch_size,
                adaptive_method=adaptive_method,
                max_T=args.max_T,
                append=append,
                debug=args.debug,
                max_rollout_steps=rollout_steps_budget,
                budget_metadata=budget_metadata,
                system_name=args.system,
                base_T=args.base_T,
                random_horizons=args.random,
                invert_horizons=args.invert,
                first_seed=args.first_seed,
            )

    print(f"\nModels saved to {model_root}")
    print("\n" + "=" * 50)
    print("Training Complete")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
