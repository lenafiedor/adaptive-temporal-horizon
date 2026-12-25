# Adaptive Temporal Horizon in Auto-Regressive Models

This repository contains the source code for the Master Thesis project "Adaptive Temporal Horizon in Auto-Regressive Models".
Specifically, we implement adaptive temporal horizons for training a multi-layer perceptron (MLP) to forecast chaotic dynamical systems (Rössler, Lorenz-63, Lorenz-96) and the measured Santa Fe laser recording.


## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/) package manager
- Bash 4.3 or newer for `scripts/run_experiments.sh`


## Before you begin

### Setup

```bash
cd adaptive-temporal-horizon
uv sync --locked
```

This creates `.venv` with the package versions pinned in `uv.lock`, which are the ones the thesis results were produced with (Python 3.13, PyTorch 2.14, NumPy 2.5), and installs the commands below. From now on, we will use the `uv run` command wrapper to run scripts.

### Linter & Formatter

We use [Ruff package](https://docs.astral.sh/ruff/) for linting and formatting.

Before committing, please make sure to run the following commands:

```bash
uv run ruff check
uv run ruff format
```

A pre-commit hook in `.githooks/` enforces this: it blocks a commit when a staged
Python file fails `ruff check` or `ruff format --check` (on the staged content), or
when the unit tests fail. Enable it once per clone:

```bash
git config core.hooksPath .githooks
```

Bypass it in an emergency with `git commit --no-verify`.

## Usage

### MLP Training

> [!NOTE]
> MLP architecture is strongly inspired by [Temporal horizons in forecasting](https://github.com/vboussange/temporal_horizons_in_forecasting) repository.

Train MLPs to learn the selected dynamical system. By default, the command trains both fixed-horizon models for `T=1..max_T` and adaptive models.

```bash
uv run train-mlp                            # Train MLPs with both fixed and adaptive training horizon
uv run train-mlp --single -T 10             # Train a single model with T = 10
uv run train-mlp --single --adaptive        # Train a single adaptive model (linear scheduler)
uv run train-mlp --fixed --max-T 8          # Train fixed models for T = 1..8
uv run train-mlp --method lyapunov-mean     # Train adaptive models with the Lyapunov-mean method
uv run train-mlp --budget-based --max-T 10  # Train fixed/adaptive models under the same budget
uv run train-mlp --system rossler           # Train on Rossler dynamics
```

**Args:**

| Name                    | Description                                                                                  | Values                                                                                               | Default value                 |
|-------------------------|----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|-------------------------------|
| `--epochs` `-e`         | Number of training epochs                                                                    | int                                                                                                  | `config.EPOCHS`               |
| `--single`              | Train a single model; combine with `--adaptive` for adaptive training                        | true \| false                                                                                        | false                         |
| `-T`                    | Training horizon for fixed `--single` mode                                                   | int                                                                                                  | 1                             |
| `--fixed`, `-f`         | Train only fixed-horizon models                                                              | true \| false                                                                                        | false                         |
| `--adaptive`, `-a`      | Train only adaptive models (uses `linear-scheduler` by default)                              | true \| false                                                                                        | false                         |
| `--method`              | Adaptive training method                                                                     | `lyapunov-mean` \| `weighted-loss` \| `linear-scheduler` \| `validation-search` \| `error-truncated` | None                          |
| `--random`              | `lyapunov-mean`: randomly permute the horizons across samples (LMR control)                  | true \| false                                                                                        | false                         |
| `--invert`              | `lyapunov-mean`: longer instead of shorter horizons for unstable samples                     | true \| false                                                                                        | false                         |
| `--spread`              | `lyapunov-mean`: horizons range over base T ± this value                                     | int ≥ 0                                                                                              | `config.SPREAD`               |
| `--tolerance`           | `error-truncated`: normalized RMSE at which the rollout loss stops                           | float > 0                                                                                            | `config.TRUNCATION_TOLERANCE` |
| `--tolerance-from-fsle` | `error-truncated`: derive the tolerance from the finite-size Lyapunov exponent               | true \| false                                                                                        | false                         |
| `--growth`              | `error-truncated`: stop at this multiple of the batch-median one-step RMSE                   | float > 1                                                                                            | None                          |
| `--base-T`              | Override the center horizon for `lyapunov-mean` or `weighted-loss`                           | int, 1..`config.MAX_TRAIN_T`                                                                         | Lyapunov-fraction rule        |
| `--max-T`               | Maximum horizon used in aggregate training                                                   | int                                                                                                  | `config.MAX_TRAIN_T`          |
| `--Ts`                  | Train only these fixed horizons instead of `1..max_T`                                        | int list                                                                                             | None                          |
| `--budget-based`        | Train fixed and adaptive models under one budget (see [Training regimes](#training-regimes)) | true \| false                                                                                        | false                         |
| `--epochs-per-T`        | Budget mode epochs for each fixed horizon                                                    | int                                                                                                  | 20                            |
| `--n-seeds` `-s`        | Number of seeds for aggregate training                                                       | int                                                                                                  | `config.NUM_SEEDS`            |
| `--first-seed`          | First seed to train; seeds `first_seed..n_seeds-1` are trained                               | int, below `--n-seeds`                                                                               | 0                             |
| `--dt`                  | Model prediction/sampling step                                                               | float                                                                                                | `config.DT`; laser: 1         |
| `--system`              | System or recording to train on                                                              | `lorenz` \| `rossler` \| `lorenz96` \| `santafe-laser`                                               | `config.DEFAULT_SYSTEM`       |
| `--data-path`           | Local Santa Fe intensity recording                                                           | path                                                                                                 | Required for laser            |
| `--batch-size`          | Batch size for training and validation loaders                                               | int                                                                                                  | `config.BATCH_SIZE`           |
| `--layer-widths`        | Hidden layer widths; excludes `--small`                                                      | int list                                                                                             | `config.LAYER_WIDTHS`         |
| `--small`               | Use the reduced network `config.SMALL_LAYER_WIDTHS` (5×5)                                    | true \| false                                                                                        | false                         |
| `--output-dir`          | Directory to save models to; existing directories are reused                                 | path                                                                                                 | None                          |
| `--debug`               | Save extra loss and gradient diagnostics                                                     | true \| false                                                                                        | false                         |

Notes:
- `--fixed` and `--adaptive` are mutually exclusive. With neither flag, both fixed and adaptive models are trained.
- `--method` selects one training method. Both scheduled methods grow T by one per stage, starting at 1, and keep Adam state across T changes.
- `--max-T` controls aggregate fixed horizons and the maximum horizon for scheduler-based adaptive methods.
- When `--output-dir` points to an existing run, training checks seeds `first_seed..n_seeds-1` and only trains missing models.
- `--tolerance`, `--tolerance-from-fsle`, and `--growth` are mutually exclusive.

### Santa Fe laser benchmark

Get the measured [Santa Fe laser recording](https://reservoirpy.readthedocs.io/en/stable/api/generated/reservoirpy.datasets.santafe_laser.html) manually and save it as a text file with one intensity value per line. The documented full recording has 10,093 samples; shorter recordings are accepted if all splits have enough history, targets, and distinct neighbors.

In the thesis, all methods are trained under the budget of the 20-epoch sweep over `T = 1..10`. For example, for the sweep and LM:

```bash
uv run train-mlp --system santafe-laser --data-path path/to/laser.dat --budget-based --epochs-per-T 20 --max-T 10 --fixed --output-dir experiments/santafe-laser/budget/fixed
uv run train-mlp --system santafe-laser --data-path path/to/laser.dat --budget-based --epochs-per-T 20 --max-T 10 --method lyapunov-mean --output-dir experiments/santafe-laser/budget/lyapunov-mean/budget_T10
uv run cross-validation --system santafe-laser --model-dir experiments/santafe-laser/budget/lyapunov-mean/budget_T10 --fixed-dir experiments/santafe-laser/budget/fixed/fixed --max-train-T 10 --output-dir experiments/santafe-laser/evaluation/budget/lyapunov-mean
```

The other methods use the same commands with their own `--method` and output directories; add `--random` for LMR and `--tolerance-from-fsle` for ET.

### Gradient Scaling

Evaluate the gradient scaling ratio from the temporal-horizon paper:

$$
g(T) = \frac{\left\| \nabla_{\theta} \mathcal{L}_x(\theta, T) \right\|}{\left\| \nabla_{\theta} \mathcal{L}_x(\theta, 1) \right\|}
$$

```bash
uv run gradient-scaling experiments/lorenz/models/dt_05/fixed_200 --include-init
uv run gradient-scaling experiments/lorenz/models/dt_05/lm_200 --groups LM --output-dir out/
```

**Args:**

| Name             | Description                                        | Values                              | Default value                         |
|------------------|----------------------------------------------------|-------------------------------------|---------------------------------------|
| `model_dir`      | Directory with checkpoints (searched recursively)  | path                                | models dir of `--system`              |
| `--max-eval-T`   | Maximum evaluation horizon                         | int                                 | `config.MAX_EVAL_T`                   |
| `--dt`           | Model prediction/sampling step                     | float                               | checkpoint metadata, else `config.DT` |
| `--system`       | Dynamical system to evaluate                       | `lorenz` \| `rossler` \| `lorenz96` | checkpoint metadata, else config      |
| `--include-init` | Also evaluate untrained models with the same seeds | flag                                | off                                   |
| `--groups`       | Only evaluate these groups, e.g., `T1 T10 LM`      | str list                            | all                                   |
| `--output-dir`   | Where to save (and look for cached) JSON and plot  | path                                | `<eval dir>/gradient_scaling`         |

### Cross-Validation

Evaluate the adaptive models of one group, and the fixed models they are compared with, across validation horizons. The command saves a JSON file containing metadata, summaries, and raw `evaluation_records` with MSE, NRMSE, SMAPE, and valid prediction times (VPT).

```bash
uv run cross-validation --model-dir experiments/lorenz/models/dt_08/lm_200 --fixed-dir experiments/lorenz/models/dt_08/fixed_200/fixed
uv run cross-validation --model-dir experiments/lorenz/models/dt_08/lm_budget --fixed-dir experiments/lorenz/models/dt_08/fixed_20/fixed
uv run cross-validation --model-dir experiments/lorenz/models/dt_08/lm_200 --fixed-dir experiments/lorenz/models/dt_08/fixed_200/fixed --max-eval-T 100 --error-metric nrmse
```

**Args:**

| Name             | Description                                               | Values                                                 | Default value                   |
|------------------|-----------------------------------------------------------|--------------------------------------------------------|---------------------------------|
| `--model-dir`    | Model directory containing `adaptive/` (and `fixed/`)     | str                                                    | required                        |
| `--fixed-dir`    | Directory with fixed models                               | str                                                    | `<model-dir>/fixed`             |
| `--output-dir`   | Directory for cross-validation JSON and plots             | str                                                    | Configured evaluation directory |
| `--max-train-T`  | Maximum fixed training horizon to include                 | int                                                    | Max fixed T found               |
| `--max-eval-T`   | Maximum validation horizon to evaluate                    | int                                                    | `config.MAX_EVAL_T`             |
| `--cached`       | Reuse a saved cross-validation JSON to replot the results | str                                                    | None                            |
| `--metric`       | Statistic shown in plots                                  | `mean` \| `median`                                     | `median`                        |
| `--error-metric` | Error shown in the cross-validation plot                  | `mse` \| `nrmse` \| `smape` \| `physical_mse`          | `mse`                           |
| `--system`       | System or recording to evaluate                           | `lorenz` \| `rossler` \| `lorenz96` \| `santafe-laser` | `config.DEFAULT_SYSTEM`         |
| `--data-path`    | Override the laser recording path saved in checkpoints    | path                                                   | Checkpoint path                 |

For a true state $x$ and prediction $\hat{x}$ with $D$ coordinates, per-step errors are:

- MSE: the training loss in normalized coordinates, averaged per batch (kept for compatibility).
- NRMSE: $\sqrt{\frac{1}{D}\sum_d \left((\hat{x}_d-x_d)/\sigma_d\right)^2}$, where $\sigma_d$ is the coordinate's standard deviation from the normalization statistics. It is about $\sqrt{2}$ for two unrelated points on the attractor.
- SMAPE: $\frac{200}{D}\sum_d |\hat{x}_d-x_d|/\max(|\hat{x}_d|+|x_d|,10^{-8})$ in physical coordinates, on a 0–200% scale, for comparison with [Horizon Forcing](https://doi.org/10.1145/3718090) (which uses 0–1). It is sensitive near zero-valued coordinates.

NRMSE and SMAPE weight every forecast starting point equally and are averaged over the evaluated steps.

The **valid prediction time** of one forecast is the number of steps before its NRMSE first **exceeds** a threshold $\varepsilon$ (zero if the first prediction fails), as in [Vlachas et al. (2020)](https://doi.org/10.1016/j.neunet.2020.02.016). Several thresholds are evaluated so conclusions can be checked for threshold sensitivity; $\varepsilon = 0.5$ is a common choice.

### Budget Comparison and Aggregate MSE

The `budget-comparison` command plots adaptive MSE and the best fixed-model MSE as a function of the budget run's `max_train_T`.
It reads the `budget_mse_results_*.json` files directly inside `--results-dir` and writes both a PNG plot and a CSV with the plotted values.

The `aggregate-mse` command plots the MSE of every method with `budget_mse_results_*.json` files below `--results-dir`. All results must have been compared with the same fixed models.

Both commands expect results of the equal-budget regime: `cross-validation` adds the `budget_` prefix when the name of `--model-dir` contains `budget`.

```bash
uv run budget-comparison --results-dir experiments/santafe-laser/evaluation/budget/lyapunov-mean --scope single 1
uv run aggregate-mse --results-dir experiments/lorenz/evaluation/dt_08 --scope single 1
```

**Args:**

| Name            | Description                                      | Values                        | Default value     |
|-----------------|--------------------------------------------------|-------------------------------|-------------------|
| `--results-dir` | Directory containing `budget_mse_results_*.json` | str                           | `config.EVAL_DIR` |
| `--metric`      | Statistic shown (`budget-comparison` only)       | `mean` \| `median`            | `median`          |
| `--scope`       | Evaluation scope used for plotted MSE values     | `overall` \| `single <T_val>` | `overall`         |

Notes:
- The default `overall` scope plots aggregate MSE across all validation horizons.
- `--scope single 1` keeps the same best fixed model selected by the overall comparison but plots its MSE at a single validation horizon.

### Optimal Horizon by Epoch Budget

Plot the fixed training horizon with the lowest cross-validation MSE for each epoch budget. The command reads the cross-validation JSON files directly inside `--results-dir`, one per epoch budget, so evaluate every budget into the same directory first (`--output-dir` of `cross-validation`):

```bash
uv run optimal-horizon --results-dir path/to/results
uv run optimal-horizon --results-dir path/to/results --scope single 1
```

### Lyapunov Exponents

Calculate and plot the chosen system with Lyapunov exponents heatmap.

```bash
uv run compute-lyapunov
uv run compute-lyapunov --system rossler --mode local --plot
```

**Args:**

| Name           | Description                         | Values                              | Default value             |
|----------------|-------------------------------------|-------------------------------------|---------------------------|
| `--mode`, `-m` | Lyapunov computation mode           | `global` \| `local`                 | `global`                  |
| `--plot`, `-p` | Plot the system trajectory          | true \| false                       | false                     |
| `--system`     | Dynamical system to analyze         | `lorenz` \| `rossler` \| `lorenz96` | `config.DEFAULT_SYSTEM`   |
| `--dt`         | Time step for the system simulation | float                               | 0.01                      |
| `--steps`      | Trajectory length                   | int                                 | `config.SIMULATION_STEPS` |

### Gradient Heatmap

Compute and plot local gradient-scaling values along a diagnostic trajectory. Pass the timestep and system the model was trained on.

```bash
uv run gradient-heatmap --model path/to/trained/model.pt --dt 0.08
uv run gradient-heatmap --model path/to/trained/model.pt --dt 0.08 --system rossler --T-val 8 --microbatch-size 4 --regenerate
```

**Args:**

| Name                | Description                                    | Values                              | Default value             |
|---------------------|------------------------------------------------|-------------------------------------|---------------------------|
| `--model`, `-m`     | Path to the trained model                      | str                                 | required                  |
| `--T-val`           | Evaluation horizon                             | int                                 | `config.MAX_EVAL_T`       |
| `--dt`              | Model prediction/sampling step                 | float                               | 0.01                      |
| `--system`          | Dynamical system for the diagnostic trajectory | `lorenz` \| `rossler` \| `lorenz96` | `config.DEFAULT_SYSTEM`   |
| `--steps`           | Post-burn-in diagnostic trajectory length      | int                                 | `config.SIMULATION_STEPS` |
| `--seed`            | Diagnostic trajectory seed                     | int                                 | `config.RANDOM_SEED`      |
| `--microbatch-size` | Samples per local gradient-scaling estimate    | int                                 | 5                         |
| `--regenerate`      | Regenerate the cached diagnostic trajectory    | true \| false                       | false                     |

### Inspect a Model

Print the configuration, metadata, and parameter shapes saved in a checkpoint:

```bash
uv run inspect-model path/to/trained/model.pt
uv run inspect-model path/to/trained/model.pt --metadata-only
```


## Reproducing Thesis Results

The models of the main experiments are trained and evaluated by one script, [`scripts/run_experiments.sh`](scripts/run_experiments.sh). By default, it runs the full grid: Lorenz, Rössler, and Lorenz-96 at the timesteps 0.05, 0.08, and 0.1; the fixed-horizon sweep and every adaptive method (LS, VS, LM, LMR, WL, ET); both training regimes (equal budget and 200 epochs); 20 seeds per group.

```bash
scripts/run_experiments.sh     # train + eval, everything
```

It uses the environment from [Setup](#setup) (`.venv/bin/python`; set `PYTHON=...` to use another interpreter).

The script runs two phases, which can also be called on their own:

| Phase   | What it does                                                                          | Output                                       |
|---------|---------------------------------------------------------------------------------------|----------------------------------------------|
| `train` | trains every model of the selected grid                                               | `experiments/<system>/models/dt_<D>/...`     |
| `eval`  | cross-validation at T_val = 1..10 and 100-step rollouts (500 for Rössler) for the VPT | `experiments/<system>/evaluation/dt_<D>/...` |

Every option narrows the grid:

```bash
scripts/run_experiments.sh --systems lorenz --dt 0.08   # one system and timestep
scripts/run_experiments.sh --methods "fixed lm et"      # only some methods
scripts/run_experiments.sh --regimes budget             # only one regime
scripts/run_experiments.sh --seeds 5 --jobs 4           # fewer seeds, fewer parallel jobs
scripts/run_experiments.sh --dry-run                    # print the commands, run nothing
scripts/run_experiments.sh eval                         # only evaluate existing models
```

| Option      | Values (default: all)      |
|-------------|----------------------------|
| `--systems` | `lorenz rossler lorenz96`  |
| `--dt`      | `0.05 0.08 0.1`            |
| `--methods` | `fixed ls vs lm lmr wl et` |
| `--regimes` | `budget 200`               |
| `--seeds`   | `20`                       |
| `--jobs`    | `8` parallel jobs          |

The script is resumable: existing models and evaluation results are skipped. The log of every job is written next to its output.

### Training regimes

- **Equal budget.** The reference is the fixed-horizon sweep T = 1..10 at 20 epochs per horizon (`fixed_20`). LM and ET are trained with `--budget-based --epochs-per-T 20`, which stops training once they have used the rollout steps of that sweep (`lm_budget`, `et_budget`).
- **200 epochs.** Fixed models T = 1..10 (`fixed_200`) and every adaptive method (`<method>_200`) are trained for 200 epochs.

Each group lives in `experiments/<system>/models/dt_<D>/<group>`, and its evaluation results in `experiments/<system>/evaluation/dt_<D>/<group>`.

ET derives its tolerance from the finite-size Lyapunov exponent (`--tolerance-from-fsle`), which is computed once and cached.

### Figures, tables, and supplementary experiments

[`scripts/thesis/`](scripts/thesis) holds the scripts behind the thesis figures and tables. They read the models and evaluations in `experiments/` and are run as modules from the repository root:

```bash
.venv/bin/python -m scripts.thesis.make_result_tables --check   # compare with the thesis, write nothing
.venv/bin/python -m scripts.thesis.make_thesis_figures          # writes to experiments/thesis_results/
```

Most scripts write directly to `thesis/figs` or `thesis/tables`. `make_thesis_figures`, `make_santafe_results` (figure), and `plot_ftle_horizons` only do so with `--copy-to thesis/figs`, and `make_et_tolerance_table` only with `--write`.

| Thesis output                                                                               | Script                                                                                                                                                                    |
|---------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| validation curves, method curves, MSE heatmaps, optimal horizons, VPT, fixed-horizon curves | `make_thesis_figures`                                                                                                                                                     |
| `table_lorenz`, `table_rossler`, `table_rossler_small`, `table_lorenz96`                    | `make_result_tables`                                                                                                                                                      |
| `table_nrmse`, `table_smape`                                                                | `make_metric_tables`                                                                                                                                                      |
| `santafe`, `table_santafe`                                                                  | `make_santafe_results`                                                                                                                                                    |
| `lorenz_lle_heatmap`, `lorenz_lle_histogram`                                                | `plot_lle_figures`                                                                                                                                                        |
| `lorenz_ftle_horizon_heatmap`                                                               | `plot_ftle_horizons --system lorenz --dt 0.08 --spread 1`                                                                                                                 |
| `et_horizon`, `forecast_example`, `gamma_sensitivity`                                       | `plot_et_horizon`, `plot_forecast_example`, `plot_gamma_sensitivity`                                                                                                      |
| `epoch_sweep`                                                                               | `run_epoch_sweep.sh`, then `summarize_epoch_sweep`, `plot_epoch_sweep`                                                                                                    |
| `table_uncapped`                                                                            | `run_uncapped.sh`, then `analyze_uncapped`, `make_uncapped_table`                                                                                                         |
| `table_et_tolerance`                                                                        | `run_truncation_sweep.sh`, then `make_et_tolerance_table`                                                                                                                 |
| FTLE diagnostics (numbers in the text)                                                      | `run_spread_sweep.sh`, then `analyze_spread_sweep`; `ftle_error_correlation --seeds 20`, `ftle_baseline_predictors`, `lle_error_correlation`, `horizon_oracle --seeds 20` |
| horizon schematics, `lorenz_laps`                                                           | `adaptive_horizon.visualization.plot_horizon_schematics`, `adaptive_horizon.visualization.plot_crossings`                                                                 |

`table_horizons` and `table_et_forcing` were compiled by hand. [`scripts/thesis/data/`](scripts/thesis/data) holds summary files that no script generates: the fixed-horizon curves and optima (`numbers.json`, `optimal_horizon_budget.json`), the valid prediction times (`vpt.json`), and the pooled results behind `table_et_forcing` (`et_forcing_pooled.json`). Update them by hand if models are retrained.

### Not covered

- The **Santa Fe laser** is trained with `train-mlp` directly (see [Santa Fe laser benchmark](#santa-fe-laser-benchmark)).
- The **5×5 Rössler network** is also trained with `train-mlp`, using the arguments of the main grid plus `--small`, for example:

  ```bash
  uv run train-mlp --system rossler --dt 0.08 --small --budget-based --epochs-per-T 20 --max-T 10 --method lyapunov-mean --output-dir experiments/rossler/small/models/dt_08/lm_budget
  ```
