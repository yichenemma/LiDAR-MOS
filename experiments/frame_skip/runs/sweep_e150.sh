#!/usr/bin/env bash
# 150-epoch study (paper schedule). E0 = authors' gap-1 model (evaluated separately).
#   E1 fixed gap 8 -> E2 random gap 1-16 per scan -> E3 fixed gap 16, each followed by its
#   cross-gap row. A failed step is reported and the chain moves on, so one problem does not
#   cost the remaining runs. Safe to re-run: training resumes, finished evaluations are skipped.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=~/miniforge3/envs/lidar-mos/bin/python
RUN=experiments/frame_skip/run_frame_skip.py
SEQ=data/semantic_kitti/sequences

step() {  # step <description> <command...>
  echo "==== $(date) $1"
  shift
  "$@" || echo "==== $(date) FAILED (exit $?): $*"
}
drop_train_residuals() {
  for s in 00 01 02 03 04 05 06 07 09 10; do rm -rf "$SEQ/$s/residual_images_$1"; done
}

step "E1 train gap 8" $PY $RUN --gap 8 --epochs 150 --tag e150 --auto-resume
drop_train_residuals 8
step "E1 cross-eval" $PY $RUN --gap 8 --tag e150 --eval-gap 0 1 2 4 16 random

step "E2 train random gap 1-16" $PY $RUN --random-gap 1 16 --epochs 150 --tag e150 --auto-resume
step "E2 cross-eval" $PY $RUN --random-gap 1 16 --tag e150 --eval-gap 0 1 2 4 8 16

step "E3 train gap 16" $PY $RUN --gap 16 --epochs 150 --tag e150 --auto-resume
drop_train_residuals 16
step "E3 cross-eval" $PY $RUN --gap 16 --tag e150 --eval-gap 0 1 2 4 8 random

step "results table" $PY $RUN --collect
step "excel" $PY experiments/frame_skip/make_results_xlsx.py
echo "==== $(date) sweep done"
