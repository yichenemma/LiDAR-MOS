#!/usr/bin/env bash
# Fill the train-gap x test-gap table: gap 8 row, then train gaps 4, 16, 2 (30 epochs) and
# cross-evaluate each. Training-sequence residuals of a gap are deleted once it is trained
# (sequence 08's are kept for evaluation).
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=~/miniforge3/envs/lidar-mos/bin/python
RUN=experiments/frame_skip/run_frame_skip.py
SEQ=data/semantic_kitti/sequences
TEST_GAPS=(0 1 2 4 8 16)

drop_train_residuals() {
  for s in 00 01 02 03 04 05 06 07 09 10; do rm -rf "$SEQ/$s/residual_images_$1"; done
}
others() { for g in "${TEST_GAPS[@]}"; do if [ "$g" != "$1" ]; then echo "$g"; fi; done; }

echo "==== $(date) gap 8 row"
$PY $RUN --gap 8 --tag e30 --eval-gap $(others 8)
drop_train_residuals 8

for gap in 4 16 2; do
  echo "==== $(date) train gap $gap"
  $PY $RUN --gap "$gap" --epochs 30 --tag e30
  drop_train_residuals "$gap"
  echo "==== $(date) cross-eval gap $gap"
  $PY $RUN --gap "$gap" --tag e30 --eval-gap $(others "$gap")
  $PY $RUN --collect
done
echo "==== $(date) sweep done"
