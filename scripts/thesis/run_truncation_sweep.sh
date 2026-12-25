#!/usr/bin/env bash
# Tolerance sweep for the error-truncated method (model-based per-sample
# horizons), 200 epochs, T_max = config max_train_T.
#
# Each sample's rollout loss stops at the first step whose RMSE (normalized
# coordinates) exceeds the tolerance. Small tolerances approach fixed T=1,
# large ones fixed T=T_max.
#
# --mode growth uses the scale-free threshold instead: stop once the RMSE
# exceeds k times the batch-median one-step RMSE (train.py --growth k).
#
# Models: experiments/<system>/models/dt_<DT>/error_truncated/{tol,growth}_<X>/adaptive/
# Resumable: train.py appends missing seeds.
#
# Usage: scripts/thesis/run_truncation_sweep.sh [--dry-run] [--jobs N] [--seeds N] [--mode tolerance|growth]
#        [--combos "rossler:1 rossler:05"] [--values "0.05 0.1 0.3 0.7"]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

PY=.venv/bin/python
JOBS=8
N_SEEDS=5
DRY_RUN=""
COMBOS=("lorenz96:1" "lorenz:05")
TOLERANCES=(0.03 0.1 0.3 1.0)
GROWTHS=(2 3 5 10)
MODE=tolerance
VALUES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --seeds) N_SEEDS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --combos) read -r -a COMBOS <<<"$2"; shift 2 ;;
    --values) read -r -a VALUES <<<"$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

dt_value() { case "$1" in 05) echo 0.05 ;; 08) echo 0.08 ;; 1) echo 0.1 ;; esac; }

JOB_LIST=()
for combo in "${COMBOS[@]}"; do
  IFS=: read -r system dt_tag <<<"$combo"
  case "$MODE" in
    tolerance) values=("${TOLERANCES[@]}"); prefix=tol; flag=--tolerance ;;
    growth) values=("${GROWTHS[@]}"); prefix=growth; flag=--growth ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
  esac
  [[ ${#VALUES[@]} -gt 0 ]] && values=("${VALUES[@]}")
  for value in "${values[@]}"; do
    out="experiments/$system/models/dt_$dt_tag/error_truncated/${prefix}_$value"
    JOB_LIST+=("mkdir -p $out/logs && OMP_NUM_THREADS=1 KMP_WARNINGS=0 $PY -m adaptive_horizon.training.train -a --method error-truncated $flag $value --n-seeds $N_SEEDS --system $system --dt $(dt_value "$dt_tag") --output-dir $out > $out/logs/train.log 2>&1 && echo done: $out || echo FAILED: $out")
  done
done

echo "${#JOB_LIST[@]} jobs x $N_SEEDS seeds, $JOBS in parallel"
if [[ -n "$DRY_RUN" ]]; then
  printf '%s\n' "${JOB_LIST[@]}"
  exit 0
fi
printf '%s\0' "${JOB_LIST[@]}" | xargs -0 -n 1 -P "$JOBS" bash -c 'eval "$1"' _
