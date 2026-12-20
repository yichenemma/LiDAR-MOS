#!/bin/bash
# Upload the offline W&B runs written by the cluster jobs, then add each finished run's
# point-wise scores (eval/scores.txt) to its W&B summary and write results.csv.
# Run on the login node (it has internet); safe to re-run, already-synced files are skipped.
#
#   experiments/frame_skip/alliance/sync_wandb.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SCRATCH="${SCRATCH:-$HOME/scratch}"
RUNS_DIR="${RUNS_DIR:-$SCRATCH/lidar-mos-runs}"
source "$HERE/modules.sh"
source "${ENV_DIR:-$HOME/envs/lidar-mos}/bin/activate"

shopt -s nullglob
offline=("$RUNS_DIR"/*/model/wandb/offline-run-* "$RUNS_DIR"/*/evalgap*/wandb/offline-run-*)
if [ ${#offline[@]} -gt 0 ]; then
  # files of a run resumed over several jobs are uploaded in start-time order into one W&B run
  wandb sync "${offline[@]}"
fi
python "$HERE/../run_frame_skip.py" --runs-dir "$RUNS_DIR" --push-final
python "$HERE/../run_frame_skip.py" --runs-dir "$RUNS_DIR" --collect
