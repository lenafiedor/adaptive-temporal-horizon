#!/usr/bin/env bash
# Train and evaluate the models of the main thesis experiments.
#
# Usage: scripts/run_experiments.sh [train] [eval] [options]
#
# Phases (default: both)
#   train   train every model of the grid
#   eval    cross-validate the models (T_val = 1..10) and roll them out for the
#           valid prediction time
#
# Options (default: the full grid)
#   --systems "LIST"   lorenz rossler lorenz96
#   --dt "LIST"        0.05 0.08 0.1
#   --methods "LIST"   fixed ls vs lm lmr wl et
#   --regimes "LIST"   budget 200
#   --seeds N          seeds per model group (default: 20)
#   --jobs N           parallel jobs (default: 8)
#   --dry-run          print the commands instead of running them
#
# Models go to experiments/<system>/models/dt_<D>/<group> (<D> = 05, 08, 1), and
# their evaluation results to experiments/<system>/evaluation/dt_<D>/<group>:
#   budget   fixed_20         fixed T = 1..10, 20 epochs each
#            {lm,et}_budget   LM, ET with the rollout steps of that sweep
#   200      fixed_200        fixed T = 1..10, 200 epochs
#            <method>_200     LM, LMR, LS, VS, WL, ET, 200 epochs
# Existing models and evaluation results are skipped, so a run can be resumed.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
SYSTEMS=(lorenz rossler lorenz96)
DTS=(0.05 0.08 0.1)
METHODS=(fixed ls vs lm lmr wl et)
REGIMES=(budget 200)
SEEDS=20
JOBS=8
DRY_RUN=""
PHASES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --systems) read -r -a SYSTEMS <<<"$2"; shift 2 ;;
    --dt) read -r -a DTS <<<"$2"; shift 2 ;;
    --methods) read -r -a METHODS <<<"$2"; shift 2 ;;
    --regimes) read -r -a REGIMES <<<"$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    train | eval) PHASES+=("$1"); shift ;;
    -h | --help) sed -n '2,26p' "$0" | cut -c3-; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done
[[ ${#PHASES[@]} -gt 0 ]] || PHASES=(train eval)

export OMP_NUM_THREADS=1

# Adaptive methods trained in each regime.
BUDGET_METHODS=(lm et)
EPOCH_METHODS=(lm lmr ls vs wl et)

selected() {  # <method>: whether --methods includes it
  local m
  for m in "${METHODS[@]}"; do [[ "$m" == "$1" ]] && return 0; done
  return 1
}

method_args() {  # <method>: train.py arguments of an adaptive method
  case "$1" in
    ls) echo "-a --method linear-scheduler" ;;
    vs) echo "-a --method validation-search" ;;
    lm) echo "-a --method lyapunov-mean" ;;
    lmr) echo "-a --method lyapunov-mean --random" ;;
    wl) echo "-a --method weighted-loss" ;;
    et) echo "-a --method error-truncated --tolerance-from-fsle" ;;
  esac
}

run() {  # <log file> <command...>: run in the background, at most $JOBS at once
  local log="$1"
  shift
  if [[ -n "$DRY_RUN" ]]; then
    echo "$*"
    return
  fi
  while [[ $(jobs -rp | wc -l) -ge $JOBS ]]; do wait -n; done
  mkdir -p "$(dirname "$log")"
  { "$@" >"$log" 2>&1 && echo "done: $log" || echo "FAILED: $log"; } &
}

train() {  # <output dir> <train.py arguments...>: one job per seed
  local out="$1" s
  shift
  for ((s = 0; s < SEEDS; s++)); do
    run "$out/logs/seed$s.log" "$PY" -m adaptive_horizon.training.train "$@" \
      --first-seed "$s" --n-seeds $((s + 1)) --output-dir "$out"
  done
}

evaluate() {  # <output dir> <model dir> <fixed-model dir>
  if compgen -G "$1/*mse_results*.json" >/dev/null; then return; fi
  run "$1/eval.log" "$PY" -m adaptive_horizon.evaluation.cross_validation \
    --system "$system" --model-dir "$2" --fixed-dir "$3/fixed" \
    --max-train-T 10 --max-eval-T 10 --output-dir "$1"
}

for phase in "${PHASES[@]}"; do
  for system in "${SYSTEMS[@]}"; do
    for dt in "${DTS[@]}"; do
      d="${dt#0.}"
      d="${d%0}"  # 0.05 -> 05, 0.08 -> 08, 0.1 -> 1
      models="experiments/$system/models/dt_$d"
      results="experiments/$system/evaluation/dt_$d"
      for regime in "${REGIMES[@]}"; do
        if [[ "$regime" == budget ]]; then
          epochs=20
          regime_args=(--budget-based --epochs-per-T 20)
          methods=("${BUDGET_METHODS[@]}")
        else
          epochs=200
          regime_args=(--epochs 200)
          methods=("${EPOCH_METHODS[@]}")
        fi
        fixed="$models/fixed_$epochs"
        common=(--system "$system" --dt "$dt" --max-T 10)

        if [[ "$phase" == train ]] && selected fixed; then
          train "$fixed" "${common[@]}" -f --epochs "$epochs"
        fi
        for m in "${methods[@]}"; do
          selected "$m" || continue
          group="${m}_$regime"
          if [[ "$phase" == train ]]; then
            # shellcheck disable=SC2046  # method_args is split into separate arguments
            train "$models/$group" "${common[@]}" "${regime_args[@]}" $(method_args "$m")
          else
            evaluate "$results/$group" "$models/$group" "$fixed"
          fi
        done
      done

      if [[ "$phase" == eval ]]; then
        # Valid prediction time: 100-step rollouts, 500 on Rössler (slower error growth).
        steps=100
        [[ "$system" == rossler ]] && steps=500
        run "$results/long_horizon_$steps/eval.log" "$PY" -m adaptive_horizon.evaluation.long_horizon \
          --system "$system" --dt-tag "$d" --max-eval-T "$steps"
      fi
    done
  done
  wait
done
