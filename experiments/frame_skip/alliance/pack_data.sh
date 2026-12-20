#!/bin/bash
# On your workstation: pack SemanticKITTI seqs 00-10 (scans, labels, poses, calib) into one
# uncompressed tar for the cluster. Residual images are left out: each job regenerates them on
# the node's local disk, which is faster than copying them and avoids many small files on /scratch.
#
#   experiments/frame_skip/alliance/pack_data.sh            # -> data/semantic_kitti.tar (~44 GB)
#   rsync -avP data/semantic_kitti.tar <user>@rorqual.alliancecan.ca:scratch/
# or, without a local copy, stream it straight to the cluster:
#   experiments/frame_skip/alliance/pack_data.sh - | ssh <user>@rorqual.alliancecan.ca 'cat > scratch/semantic_kitti.tar'
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="${1:-$REPO/data/semantic_kitti.tar}"
PY="${PYTHON:-$HOME/miniforge3/envs/lidar-mos/bin/python}"

"$PY" "$REPO/experiments/frame_skip/setup_data.py" --root "$REPO/data/semantic_kitti" --check >&2
tar -cf "$OUT" -C "$REPO/data" --exclude='residual_images_*' --exclude='_downloads' \
  --exclude='*.part' --exclude='*.smoke' semantic_kitti
[ "$OUT" = "-" ] || ls -lh "$OUT"
