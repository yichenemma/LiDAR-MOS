#!/usr/bin/env bash
# Run the frame-skipping experiment for several gaps, one after another, then summarize.
#
#   experiments/frame_skip/run_sweep.sh 1 2 4 8
#   experiments/frame_skip/run_sweep.sh 1 4 -- --epochs 50 --tag short
#
# Everything after `--` is passed to run_frame_skip.py for every gap.
# Set DELETE_RESIDUALS=1 to remove each gap's residual images (~12 GB) once its run is evaluated.
# Set PYTHON to override the interpreter (default: the lidar-mos conda env).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-$HOME/miniforge3/envs/lidar-mos/bin/python}"
DATA_ROOT="${DATA_ROOT:-$HERE/../../data/semantic_kitti}"

gaps=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do gaps+=("$1"); shift; done
[ $# -gt 0 ] && shift  # drop the --
if [ ${#gaps[@]} -eq 0 ]; then
  echo "usage: $0 GAP [GAP ...] [-- run_frame_skip.py args]" >&2
  exit 1
fi

for gap in "${gaps[@]}"; do
  echo "================ gap $gap ================"
  "$PYTHON" "$HERE/run_frame_skip.py" --gap "$gap" --data-root "$DATA_ROOT" "$@"
  if [ "${DELETE_RESIDUALS:-0}" = "1" ]; then
    rm -rf "$DATA_ROOT"/sequences/*/residual_images_"$gap"
  fi
done

"$PYTHON" "$HERE/run_frame_skip.py" --collect
