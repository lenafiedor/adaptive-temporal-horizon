# Adaptive Temporal Horizon in Auto-Regressive Models

This repository contains the source code for Master Thesis project "Adaptive Temporal Horizon in Auto-Regressive Models".
It is an extension of the ideas presented in [Adaptive Temporal Horizon in Auto-Regressive Models](https://arxiv.org/abs/2506.03889). Specifically, we implement an Adaptive Temporal Horizon for training a multi-layer perceptron (MLP) to learn chaotic dynamical system trajectories such as Lorenz and Rossler.


## Requirements

- Python 3.13
- Poetry package manager


## Before you begin

### Setup

```bash
cd adaptive-temporal-horizon
python -m venv ./.venv
source ./.venv/bin/activate
pip install poetry
poetry install
```

From now on, we will use the `poetry run` command wrapper to run scripts.

### Linter & Formatter

We use [Ruff package](https://docs.astral.sh/ruff/) for linting and formatting.

Before committing, please make sure to run the following commands:

```bash
poetry run ruff check
poetry run ruff format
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
poetry run train-mlp                            # Train MLPs with both fixed and adaptive training horizon
poetry run train-mlp --single -T 10             # Train a single model with T = 10
poetry run train-mlp --single --adaptive        # Train a single adaptive model
poetry run train-mlp --fixed --max-T 8          # Train fixed models for T = 1..8
poetry run train-mlp --method lyapunov-mean     # Train adaptive models with the Lyapunov-mean method
poetry run train-mlp --budget-based --max-T 10  # Train fixed/adaptive models under the same budget
poetry run train-mlp --system rossler           # Train on Rossler dynamics
```

**Args:**

| Name               | Description                                                           | Values                                                                                               | Default value           |
|--------------------|-----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|-------------------------|
| `--epochs` `-e`    | Number of training epochs                                             | int                                                                                                  | `config.EPOCHS`         |
| `--single`         | Train a single model; combine with `--adaptive` for adaptive training | true \| false                                                                                        | false                   |
| `-T`               | Training horizon for fixed `--single` mode                            | int                                                                                                  | 1                       |
| `--fixed`, `-f`    | Train only fixed-horizon models                                       | true \| false                                                                                        | false                   |
| `--adaptive`, `-a` | Train only adaptive models (uses `linear-scheduler` by default)       | true \| false                                                                                        | false                   |
| `--method`         | Adaptive training method                                              | `lyapunov-mean` \| `weighted-loss` \| `linear-scheduler` \| `validation-search` \| `error-truncated` | None                    |
| `--base-T`         | Override the center horizon for `lyapunov-mean` or `weighted-loss`    | int, 1..`config.MAX_TRAIN_T`                                                                         | Lyapunov-fraction rule  |
| `--max-T`          | Maximum horizon used in aggregate training                            | int                                                                                                  | `config.MAX_TRAIN_T`    |
| `--budget-based`   | Train fixed and adaptive models under one budget                      | true \| false                                                                                        | false                   |
| `--epochs-per-T`   | Budget mode epochs for each fixed horizon                             | int                                                                                                  | 20                      |
| `--n-seeds` `-s`   | Number of seeds for aggregate training                                | int                                                                                                  | `config.NUM_SEEDS`      |
| `--dt`             | Model prediction/sampling step                                        | float                                                                                                | `config.DT`; laser: 1   |
| `--system`         | System or recording to train on                                       | `lorenz` \| `rossler` \| `lorenz96` \| `santafe-laser`                                               | `config.DEFAULT_SYSTEM` |
| `--data-path`      | Local Santa Fe intensity recording                                    | path                                                                                                 | Required for laser      |
| `--batch-size`     | Batch size for training and validation loaders                        | int                                                                                                  | `config.BATCH_SIZE`     |
| `--output-dir`     | Directory to save models to; existing directories are reused          | path                                                                                                 | None                    |
| `--debug`          | Save extra loss and gradient diagnostics                              | true \| false                                                                                        | false                   |

Notes:
- `--fixed` and `--adaptive` are mutually exclusive. With neither flag, both fixed and adaptive models are trained.
- `--method` selects one training method. Both scheduled methods grow T by one per stage, starting at 1, and keep Adam state across T changes.
- `--max-T` controls aggregate fixed horizons and the maximum horizon for scheduler-based adaptive methods.
- When `--output-dir` points to an existing run, training checks seeds `0..n_seeds-1` and only trains missing models.

### Santa Fe laser benchmark

Get the measured [Santa Fe laser recording](https://reservoirpy.readthedocs.io/en/stable/api/generated/reservoirpy.datasets.santafe_laser.html) manually and save it as a text file with one intensity value per line. The documented full recording has 10,093 samples; shorter recordings are accepted if all splits have enough history, targets, and distinct neighbors.

```bash
poetry run train-mlp --system santafe-laser --data-path /absolute/path/laser.dat --fixed --output-dir experiments/santafe-laser/run
poetry run train-mlp --system santafe-laser --data-path /absolute/path/laser.dat --method lyapunov-mean --output-dir experiments/santafe-laser/run
poetry run cross-validation --system santafe-laser --model-dir experiments/santafe-laser/run --max-eval-T 10
```

### Gradient Scaling

Evaluate the gradient scaling ratio from the temporal-horizon paper:

$$
g(T) = \frac{\left\| \nabla_{\theta} \mathcal{L}_x(\theta, T) \right\|}{\left\| \nabla_{\theta} \mathcal{L}_x(\theta, 1) \right\|}
$$

```bash
poetry run gradient-scaling experiments/lorenz/models/dt_05/fixed_200 --include-init
poetry run gradient-scaling experiments/lorenz/models/dt_05/lm_200 --groups LM --output-dir out/
```

**Args:**

| Name             | Description                                        | Values                              | Default value                         |
|------------------|----------------------------------------------------|-------------------------------------|---------------------------------------|
| `model_dir`      | Directory with checkpoints (searched recursively)  | path                                | models dir of `--system`              |
| `--max-eval-T`   | Maximum evaluation horizon                         | int                                 | `config.MAX_EVAL_T`                   |
| `--dt`           | Model prediction/sampling step                     | float                               | checkpoint metadata, else `config.DT` |
| `--system`       | Dynamical system to evaluate                       | `lorenz` \| `rossler` \| `lorenz96` | checkpoint metadata, else config      |
| `--include-init` | Also evaluate untrained models with the same seeds | flag                                | off                                   |
| `--groups`       | Only evaluate these groups, e.g. `T1 T10 LM`       | str list                            | all                                   |
| `--output-dir`   | Where to save (and look for cached) JSON and plot  | path                                | `<eval dir>/gradient_scaling`         |

### Cross-Validation

Evaluate fixed and adaptive models across validation horizons. The command saves a JSON file containing metadata, summaries, and raw `evaluation_records` with MSE, NRMSE, SMAPE, and valid prediction times (VPT).

```bash
poetry run cross-validation --model-dir experiments/lorenz/models/dt_08
poetry run cross-validation --model-dir experiments/lorenz/models/dt_08/lm_budget --fixed-dir experiments/lorenz/models/dt_08/fixed_20/fixed
poetry run cross-validation --model-dir experiments/lorenz/models/dt_08 --max-eval-T 200 --error-metric nrmse
```

**Args:**

| Name             | Description                                               | Values                                                 | Default value                   |
|------------------|-----------------------------------------------------------|--------------------------------------------------------|---------------------------------|
| `--model-dir`    | Model directory containing `fixed/` and `adaptive/`       | str                                                    | required                        |
| `--fixed-dir`    | Directory with fixed models                               | str                                                    | Inferred from `--model-dir`     |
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
The helper reads generated `budget_mse_results_*.json` files and writes both a PNG plot and a CSV with the plotted values.

The `aggregate-mse` command plots MSEs obtained from all fixed and adaptive subdirectories.

```bash
poetry run budget-comparison --results-dir experiments/santafe-laser/evaluation/budget/lyapunov-mean --scope single 1
poetry run aggregate-mse --results-dir experiments/lorenz/evaluation --scope single 1
```

**Args:**

| Name            | Description                                      | Values                        | Default value     |
|-----------------|--------------------------------------------------|-------------------------------|-------------------|
| `--results-dir` | Directory containing `budget_mse_results_*.json` | str                           | `config.EVAL_DIR` |
| `--metric`      | Statistic shown in plots                         | `mean` \| `median`            | `median`          |
| `--scope`       | Evaluation scope used for plotted MSE values     | `overall` \| `single <T_val>` | `overall`         |
| `--output`      | Output path                                      | str                           | Auto-generated    |

Notes:
- The default `overall` scope plots aggregate MSE across all validation horizons.
- `--scope single 1` keeps the same best fixed model selected by the overall comparison but plots its MSE at a single validation horizon.

### Optimal Horizon by Epoch Budget

Plot the fixed training horizon with the lowest cross-validation MSE for each epoch budget:

```bash
poetry run optimal-horizon --results-dir experiments/lorenz/evaluation/budget_epochs
poetry run optimal-horizon --results-dir experiments/lorenz/evaluation/budget_epochs --scope single 1
```

### Lyapunov Exponents

Calculate and plot the chosen system with Lyapunov exponents heatmap.

```bash
poetry run compute-lyapunov
poetry run compute-lyapunov --system rossler --mode local --plot
```

**Args:**

| Name           | Description                         | Values                              | Default value           |
|----------------|-------------------------------------|-------------------------------------|-------------------------|
| `--mode`, `-m` | Lyapunov computation mode           | `global` \| `local`                 | `global`                |
| `--plot`, `-p` | Plot the system trajectory          | true \| false                       | false                   |
| `--system`     | Dynamical system to analyze         | `lorenz` \| `rossler` \| `lorenz96` | `config.DEFAULT_SYSTEM` |
| `--dt`         | Time step for the system simulation | float                               | `config.DT`             |
| `--steps`      | Trajectory length                   | int                                 | 10000                   |

### Gradient Heatmap

Compute and plot local gradient-scaling values along a diagnostic trajectory.

```bash
poetry run gradient-heatmap --model path/to/trained/model.pt
poetry run gradient-heatmap --model path/to/trained/model.pt --system rossler --T-val 8 --microbatch-size 4 --regenerate
```

**Args:**

| Name                | Description                                    | Values                              | Default value             |
|---------------------|------------------------------------------------|-------------------------------------|---------------------------|
| `--model`, `-m`     | Path to the trained model                      | str                                 | required                  |
| `--T-val`           | Evaluation horizon                             | int                                 | `config.MAX_EVAL_T`       |
| `--dt`              | Model prediction/sampling step                 | float                               | `config.DT`               |
| `--system`          | Dynamical system for the diagnostic trajectory | `lorenz` \| `rossler` \| `lorenz96` | `config.DEFAULT_SYSTEM`   |
| `--steps`           | Post-burn-in diagnostic trajectory length      | int                                 | `config.TRAJECTORY_STEPS` |
| `--seed`            | Diagnostic trajectory seed                     | int                                 | `config.RANDOM_SEED`      |
| `--microbatch-size` | Samples per local gradient-scaling estimate    | int                                 | 1                         |
| `--regenerate`      | Regenerate the cached diagnostic trajectory    | true \| false                       | false                     |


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
scripts/run_experiments.sh --methods "fixed lm et"      # only some methods, one regime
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

### Not covered

- The **Santa Fe laser** and the **5×5 Rössler network** (`experiments/rossler/small`, `train-mlp --small`) are trained with `train-mlp` directly (see [Santa Fe laser benchmark](#santa-fe-laser-benchmark)).
