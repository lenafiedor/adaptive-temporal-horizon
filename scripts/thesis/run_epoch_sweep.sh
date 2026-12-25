#!/usr/bin/env bash
# Epochs-per-horizon sweep: fixed-horizon models T = 1..10 trained for E epochs,
# for every E in EPOCHS (Lorenz-63, dt = 0.08 by default), plus evaluation.
# Shows how the optimal fixed horizon T* moves with the training budget.
#
# Models:     experiments/<system>/models/epochs_sweep/dt_<DT>_<EEE>_epochs/fixed/
# Evaluation: experiments/<system>/evaluation/epochs_sweep/dt_<DT>_<EEE>_epochs/
#
# One job per (E, T, seed), longest first. A job is skipped if its model exists
# or another runner holds its lock (mkdir lock in <out>/.locks), so several
# runners may share the queue, e.g. a small one now and a larger one later.
# A killed runner can leave stale locks: delete <out>/.locks before resuming.
#
# Usage: scripts/thesis/run_epoch_sweep.sh [--jobs N] [--seeds N] [--system S --dt-tag D]
#        [--dry-run] [train] [eval]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

PY=.venv/bin/python
JOBS=8
N_SEEDS=10
SYSTEM=lorenz
D=08
EPOCHS=(1 2 3 4 5 8 10 15 16 20 25 30 32 64 128)
DRY_RUN=""
PHASES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --seeds) N_SEEDS="$2"; shift 2 ;;
    --system) SYSTEM="$2"; shift 2 ;;
    --dt-tag) D="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    train|eval) PHASES+=("$1"); shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done
[[ ${#PHASES[@]} -gt 0 ]] || PHASES=(train)
case "$D" in 05) DT=0.05 ;; 08) DT=0.08 ;; 1) DT=0.1 ;; *) echo "Unknown --dt-tag $D" >&2; exit 1 ;; esac

ENV="OMP_NUM_THREADS=1 KMP_WARNINGS=0 MPLCONFIGDIR=${TMPDIR:-/tmp}/mplconfig"
models_dir() { printf "experiments/%s/models/epochs_sweep/dt_%s_%03d_epochs" "$SYSTEM" "$D" "$1"; }

run_jobs() {
  echo "${#JOB_LIST[@]} jobs, $1 in parallel"
  if [[ -n "$DRY_RUN" ]]; then printf '%s\n' "${JOB_LIST[@]}"; return; fi
  printf '%s\0' "${JOB_LIST[@]}" | xargs -0 -n 1 -P "$1" bash -c 'eval "$1"' _
}

for phase in "${PHASES[@]}"; do
  JOB_LIST=()
  if [[ "$phase" == train ]]; then
    # Sort (E, T) by cost E * T, longest first.
    while read -r _ E T; do
      out="$(models_dir "$E")"
      for ((s = 0; s < N_SEEDS; s++)); do
        lock="$out/.locks/T${T}_s$s"
        log="$out/logs/T${T}_s$s.log"
        JOB_LIST+=("mkdir -p $out/logs $out/.locks; if compgen -G '$out/fixed/mlp_T${T}_seed${s}_*.pt' > /dev/null; then exit 0; fi; mkdir $lock 2>/dev/null || exit 0; if $ENV $PY -m adaptive_horizon.training.train -f --Ts $T --epochs $E --first-seed $s --n-seeds $((s + 1)) --system $SYSTEM --dt $DT --output-dir $out > $log 2>&1; then echo done: $out T$T s$s; else echo FAILED: $out T$T s$s; rmdir $lock; fi")
      done
    done < <(for E in "${EPOCHS[@]}"; do for T in $(seq 1 10); do echo "$((E * T)) $E $T"; done; done | sort -rn)
    run_jobs "$JOBS"
  else
    for E in "${EPOCHS[@]}"; do
      m="$(models_dir "$E")"
      out="${m/\/models\//\/evaluation\/}"
      JOB_LIST+=("mkdir -p $out && $ENV $PY -m adaptive_horizon.evaluation.cross_validation --system $SYSTEM --model-dir $m --fixed-dir $m/fixed --output-dir $out --max-train-T 10 > $out/eval.log 2>&1 && echo done: $out || echo FAILED: $out")
    done
    run_jobs "$JOBS"
  fi
done
