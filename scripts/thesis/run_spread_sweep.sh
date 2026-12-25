#!/usr/bin/env bash
# Spread sweep for the FTLE -> horizon mapping (lyapunov-mean), 200 epochs.
#
# Per system/dt/spread, four variants share one model directory:
#   lm    high FTLE -> shorter T (original mapping)
#   lmr   lm horizons randomly permuted (control for lm)
#   lmi   high FTLE -> longer T (inverted mapping)
#   lmir  lmi horizons randomly permuted (control for lmi; with skewed FTLE the
#         inverted horizon multiset differs from lm's, so lmr does not match it)
#
# base_T is pinned to the value the original LM runs used, and --max-T is set to
# base_T + spread so the upper side is never clipped (the default cap of 10
# made Lorenz dt=0.05 and all Rossler runs one-sided).
#
# Models: experiments/<system>/models/dt_<DT>/spread_sweep/s<SPREAD>/adaptive/
# Resumable: train.py appends missing seeds per variant.
#
# Usage: scripts/thesis/run_spread_sweep.sh [--dry-run] [--jobs N] [--seeds N]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

PY=.venv/bin/python
JOBS=5
N_SEEDS=5
DRY_RUN=""
# system:dt_tag:base_T:spreads
COMBOS=(
  "lorenz96:1:4:1,2,3,4"
  "lorenz:05:10:1,2,3,4"
)
VARIANTS=(lm lmr lmi lmir)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --seeds) N_SEEDS="$2"; shift 2 ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

dt_value() { case "$1" in 05) echo 0.05 ;; 08) echo 0.08 ;; 1) echo 0.1 ;; esac; }

JOB_LIST=()
for combo in "${COMBOS[@]}"; do
  IFS=: read -r system dt_tag base_T spreads <<<"$combo"
  IFS=, read -ra spread_list <<<"$spreads"
  for spread in "${spread_list[@]}"; do
    out="experiments/$system/models/dt_$dt_tag/spread_sweep/s$spread"
    for variant in "${VARIANTS[@]}"; do
      flags=""
      [[ "$variant" == lmi* ]] && flags+=" --invert"
      [[ "$variant" == *r ]] && flags+=" --random"
      log="$out/logs/$variant.log"
      JOB_LIST+=("mkdir -p $out/logs && OMP_NUM_THREADS=2 KMP_WARNINGS=0 $PY -m adaptive_horizon.training.train -a --method lyapunov-mean$flags --spread $spread --base-T $base_T --max-T $((base_T + spread)) --n-seeds $N_SEEDS --system $system --dt $(dt_value "$dt_tag") --output-dir $out > $log 2>&1 && echo done: $out $variant || echo FAILED: $out $variant")
    done
  done
done

echo "${#JOB_LIST[@]} jobs x $N_SEEDS seeds, $JOBS in parallel"
if [[ -n "$DRY_RUN" ]]; then
  printf '%s\n' "${JOB_LIST[@]}"
  exit 0
fi
printf '%s\0' "${JOB_LIST[@]}" | xargs -0 -n 1 -P "$JOBS" bash -c 'eval "$1"' _
