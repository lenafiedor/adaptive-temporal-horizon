#!/usr/bin/env bash
# Training horizons beyond the T=10 cap, for systems whose best fixed T sits at
# the cap (Lorenz dt=0.05, Rossler dt=0.05/0.08/0.1). 200 epochs, one job per model.
#
# - fixed T in TS (5 seeds)
# - error-truncated with T_max=ET_TMAX, tolerances in TOLERANCES (5 seeds)
#
# Models: experiments/<system>/models/dt_<DT>/uncapped/{fixed_200/fixed,et_tol_<x>/adaptive}/
# Resumable: train.py skips existing (T, seed) models.
#
# Usage: scripts/thesis/run_uncapped.sh [--dry-run] [--jobs N] [--seeds N] [--combos system:d ...]
# Note: error-truncated runs are NOT skipped if present; restrict --combos to new ones.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

PY=.venv/bin/python
JOBS=6
N_SEEDS=5
DRY_RUN=""
COMBOS=("lorenz:05" "rossler:05" "rossler:08" "rossler:1")
TS=(30 20 15 12)
ET_TMAX=30
TOLERANCES=(0.3 0.7 1.0)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --seeds) N_SEEDS="$2"; shift 2 ;;
    --combos) shift; COMBOS=(); while [[ $# -gt 0 && "$1" != --* ]]; do COMBOS+=("$1"); shift; done ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

dt_value() { case "$1" in 05) echo 0.05 ;; 08) echo 0.08 ;; 1) echo 0.1 ;; esac; }

RUN="OMP_NUM_THREADS=1 KMP_WARNINGS=0 $PY -m adaptive_horizon.training.train"
JOB_LIST=()
# Longest jobs first so the tail of the queue is short.
for T in "${TS[@]}"; do
  for combo in "${COMBOS[@]}"; do
    IFS=: read -r system d <<<"$combo"
    out="experiments/$system/models/dt_$d/uncapped/fixed_200"
    for ((s = 0; s < N_SEEDS; s++)); do
      log="$out/logs/T${T}_s$s.log"
      JOB_LIST+=("mkdir -p $out/logs && $RUN -f --Ts $T --first-seed $s --n-seeds $((s + 1)) --system $system --dt $(dt_value "$d") --output-dir $out > $log 2>&1 && echo done: $log || echo FAILED: $log")
    done
  done
  if [[ "$T" == "${TS[0]}" ]]; then
    for tol in "${TOLERANCES[@]}"; do
      for combo in "${COMBOS[@]}"; do
        IFS=: read -r system d <<<"$combo"
        out="experiments/$system/models/dt_$d/uncapped/et_tol_$tol"
        for ((s = 0; s < N_SEEDS; s++)); do
          log="$out/logs/s$s.log"
          JOB_LIST+=("mkdir -p $out/logs && $RUN -a --method error-truncated --tolerance $tol --max-T $ET_TMAX --first-seed $s --n-seeds $((s + 1)) --system $system --dt $(dt_value "$d") --output-dir $out > $log 2>&1 && echo done: $log || echo FAILED: $log")
        done
      done
    done
  fi
done

echo "${#JOB_LIST[@]} jobs, $JOBS in parallel"
if [[ -n "$DRY_RUN" ]]; then
  printf '%s\n' "${JOB_LIST[@]}"
  exit 0
fi
printf '%s\0' "${JOB_LIST[@]}" | xargs -0 -n 1 -P "$JOBS" bash -c 'eval "$1"' _
