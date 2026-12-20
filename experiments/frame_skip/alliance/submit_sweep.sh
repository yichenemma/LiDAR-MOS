#!/bin/bash
# Submit one SLURM job per frame gap (run on the Alliance login node, from anywhere).
#
#   experiments/frame_skip/alliance/submit_sweep.sh --account def-yourpi 1 2 4 8
#   EPOCHS=150 experiments/frame_skip/alliance/submit_sweep.sh --account def-yourpi 1
#   experiments/frame_skip/alliance/submit_sweep.sh --account def-yourpi 1 -- --tag seed2
#
# Everything after `--` is passed to run_frame_skip.py. Env overrides: EPOCHS DATA_TAR RUNS_DIR ENV_DIR.
# Job logs: $RUNS_DIR/slurm-mos-gap<K>-<jobid>.out   Monitor with: squeue -u $USER
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export REPO="$(cd "$HERE/../../.." && pwd)"
export JOB_SCRIPT="$HERE/train_gap.sbatch"
SCRATCH="${SCRATCH:-$HOME/scratch}"
export RUNS_DIR="${RUNS_DIR:-$SCRATCH/lidar-mos-runs}"
export DATA_TAR="${DATA_TAR:-$SCRATCH/semantic_kitti.tar}"

ACCOUNT=""
gaps=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --account) ACCOUNT="$2"; shift 2 ;;
    *) gaps+=("$1"); shift ;;
  esac
done
[ $# -gt 0 ] && shift
export EXTRA_ARGS="$*"
if [ -z "$ACCOUNT" ] || [ ${#gaps[@]} -eq 0 ]; then
  echo "usage: $0 --account def-xxx GAP [GAP ...] [-- run_frame_skip.py args]" >&2
  exit 1
fi
export ACCOUNT
[ -f "$DATA_TAR" ] || { echo "dataset tar not found: $DATA_TAR" >&2; exit 1; }
mkdir -p "$RUNS_DIR"

for gap in "${gaps[@]}"; do
  name="mos-gap$gap"
  [ -n "$EXTRA_ARGS" ] && name="$name-$(echo "$EXTRA_ARGS" | tr -c 'a-zA-Z0-9\n' '_' | cut -c1-20)"
  GAP="$gap" sbatch --account="$ACCOUNT" --job-name="$name" --output="$RUNS_DIR/slurm-%x-%j.out" \
    --export=ALL "$JOB_SCRIPT"
done
