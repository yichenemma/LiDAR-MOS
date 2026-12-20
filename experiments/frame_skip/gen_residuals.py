#!/usr/bin/env python3
# Brief: parallel version of utils/gen_residual_images.py for many sequences and frame gaps.
#
# For every frame t of each sequence it writes <root>/sequences/XX/residual_images_<g>/<t>.npy:
#   |r_t - r_{t-g}| / r_t  on pixels valid in both range images (r_{t-g} is scan t-g
#   transformed into frame t with the poses). The first g frames get an all-zero image.
# This is exactly what gen_residual_images.py computes with num_last_n = g.
# Existing complete files are skipped, so it is safe to re-run.

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils"))
from utils import load_poses, load_calib, load_vertex, range_projection  # noqa: E402

# same as config/data_preparing.yaml
H, W = 64, 2048
FOV_UP, FOV_DOWN = 3.0, -25.0
MAX_RANGE, MIN_RANGE = 50.0, 2.0
EXPECTED_BYTES = H * W * 4 + 128  # float32 array + .npy header


def lidar_poses(seq_dir):
  poses = np.array(load_poses(os.path.join(seq_dir, "poses.txt")))
  inv_frame0 = np.linalg.inv(poses[0])
  T_cam_velo = np.asarray(load_calib(os.path.join(seq_dir, "calib.txt"))).reshape((4, 4))
  T_velo_cam = np.linalg.inv(T_cam_velo)
  return np.array([T_velo_cam.dot(inv_frame0).dot(p).dot(T_cam_velo) for p in poses])


def project(points):
  return range_projection(points.astype(np.float32), H, W, FOV_UP, FOV_DOWN, MAX_RANGE, MIN_RANGE)[:, :, 3]


def compute_residual(current_scan_path, last_scan_path, T_cur_last):
  """Residual image of a scan against an earlier one (all zeros if last_scan_path is None).
  Also used by the SalsaNext data loader to compute random-gap residuals on the fly."""
  diff_image = np.zeros((H, W), dtype=np.float32)
  if last_scan_path is not None:
    current_range = project(load_vertex(current_scan_path))
    last_scan = load_vertex(last_scan_path)
    last_transformed = T_cur_last.dot(last_scan.T).T
    last_range = project(last_transformed)
    valid = (current_range > MIN_RANGE) & (current_range < MAX_RANGE) & \
            (last_range > MIN_RANGE) & (last_range < MAX_RANGE)
    diff_image[valid] = np.abs(current_range[valid] - last_range[valid]) / current_range[valid]
  return diff_image


def residual(job):
  # last_scan_path / T_cur_last are None for the first `gap` frames
  current_scan_path, last_scan_path, T_cur_last, out_file = job
  diff_image = compute_residual(current_scan_path, last_scan_path, T_cur_last)
  tmp = out_file + ".tmp"  # not *.npy, so a leftover never counts as a residual image
  with open(tmp, "wb") as f:
    np.save(f, diff_image)
  os.replace(tmp, out_file)


def complete(path):
  return os.path.exists(path) and os.path.getsize(path) == EXPECTED_BYTES


def jobs_for(root, seq, gap, max_frames):
  seq_dir = os.path.join(root, "sequences", "%02d" % seq)
  # index scans by frame number (not listing position) and refuse incomplete sequences
  poses = lidar_poses(seq_dir)
  scan_paths = [os.path.join(seq_dir, "velodyne", "%06d.bin" % t) for t in range(len(poses))]
  missing = [p for p in scan_paths[:max_frames] if not os.path.exists(p)]
  assert not missing, "seq %02d: %d scans missing, e.g. %s" % (seq, len(missing), missing[0])
  out_dir = os.path.join(seq_dir, "residual_images_%d" % gap)
  os.makedirs(out_dir, exist_ok=True)
  n = len(scan_paths) if max_frames is None else min(max_frames, len(scan_paths))
  for t in range(n):
    out_file = os.path.join(out_dir, "%06d.npy" % t)
    if not complete(out_file):
      if t >= gap:
        yield (scan_paths[t], scan_paths[t - gap], np.linalg.inv(poses[t]).dot(poses[t - gap]), out_file)
      else:
        yield (scan_paths[t], None, None, out_file)


def generate(root, seqs, gaps, workers=8, max_frames=None):
  jobs = [j for g in sorted(set(gaps)) for s in sorted(set(seqs)) for j in jobs_for(root, s, g, max_frames)]
  if not jobs:
    print("residual images for gaps %s already complete" % gaps)
    return
  with Pool(workers) as pool:
    for _ in tqdm(pool.imap_unordered(residual, jobs, chunksize=8), total=len(jobs),
                  desc="residuals gap %s" % gaps):
      pass


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", default="data/semantic_kitti")
  parser.add_argument("--seqs", type=int, nargs="+", default=list(range(11)))
  parser.add_argument("--gaps", type=int, nargs="+", required=True)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--max-frames", type=int, default=None, help="only the first N frames (testing)")
  args = parser.parse_args()
  generate(args.root, args.seqs, args.gaps, args.workers, args.max_frames)
