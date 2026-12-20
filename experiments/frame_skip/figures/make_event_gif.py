#!/usr/bin/env python3
# Brief: slide GIF of an event-camera-style view of LiDAR data on sequence 08.
#
# For each scan t, the earlier scan t - g is aligned into frame t and both are projected to range
# images (as for the residual image). A pixel emits an event when its range changes by more than
# --threshold (relative): ON = the surface came closer, OFF = it moved away, like the ON/OFF
# polarity of an event camera. Events fade over a few frames (a "time surface").
#   python experiments/frame_skip/figures/make_event_gif.py   # -> lidar_events_<start>-<end>.gif here

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
from gen_residuals import lidar_poses, project, MIN_RANGE, MAX_RANGE, W  # noqa: E402
from utils import load_vertex  # noqa: E402  (gen_residuals puts utils/ on the path)

RED, BLUE, INK, MUTED = np.array([227, 73, 72]) / 255, np.array([42, 120, 214]) / 255, "#0b0b0b", "#52514e"


def signed_change(seq_dir, poses, t, g):
  """(r_{t-g} - r_t) / r_t on pixels valid in both images (> 0: closer now), and the current range image."""
  scan = lambda i: os.path.join(seq_dir, "velodyne", "%06d.bin" % i)  # noqa: E731
  cur = project(load_vertex(scan(t)))
  last = project((np.linalg.inv(poses[t]) @ poses[t - g] @ load_vertex(scan(t - g)).T).T)
  valid = (cur > MIN_RANGE) & (cur < MAX_RANGE) & (last > MIN_RANGE) & (last < MAX_RANGE)
  change = np.zeros_like(cur)
  change[valid] = (last[valid] - cur[valid]) / cur[valid]
  return change, cur


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default=os.path.join(REPO, "data", "semantic_kitti"))
  ap.add_argument("--seq", default="08")
  ap.add_argument("--start", type=int, default=20)
  ap.add_argument("--end", type=int, default=80)
  ap.add_argument("--gap", type=int, default=1, help="frames between the compared scans")
  ap.add_argument("--threshold", type=float, default=0.1, help="relative range change that fires an event")
  ap.add_argument("--decay", type=float, default=0.6, help="fraction of an event kept from one frame to the next")
  ap.add_argument("--cols", type=int, nargs=2, default=[256, 1280], help="range-image columns shown (front-left half)")
  ap.add_argument("--fps", type=float, default=6)
  args = ap.parse_args()

  seq_dir = os.path.join(args.root, "sequences", args.seq)
  poses = lidar_poses(seq_dir)
  frames = list(range(max(args.start, args.gap), args.end))
  c0, c1 = args.cols

  fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor="white")
  ax_r = fig.add_axes([0.03, 0.5, 0.94, 0.3])
  ax_e = fig.add_axes([0.03, 0.08, 0.94, 0.3])
  on = np.zeros((64, c1 - c0))
  off = np.zeros_like(on)

  def draw(k):
    t = frames[k]
    change, cur = signed_change(seq_dir, poses, t, args.gap)
    change, cur = change[:, c0:c1], cur[:, c0:c1]
    on[:] *= args.decay
    off[:] *= args.decay
    on[change > args.threshold] = 1
    off[change < -args.threshold] = 1
    # white background; ON red and OFF blue, faded by age
    img = np.ones((64, c1 - c0, 3))
    for strength, color in ((off, BLUE), (on, RED)):
      img = img * (1 - strength[..., None]) + color * strength[..., None]
    depth = np.where(cur > 0, np.clip(cur, 0, MAX_RANGE), np.nan)

    for a in (ax_r, ax_e):
      a.clear()
      a.axis("off")
    for txt in list(fig.texts):
      txt.remove()
    ax_r.imshow(depth, cmap="viridis_r", vmin=0, vmax=MAX_RANGE, aspect="auto", interpolation="nearest")
    ax_e.imshow(img, aspect="auto", interpolation="nearest")
    fig.text(0.03, 0.94, "LiDAR « événementiel »", fontsize=18, color=INK, va="center")
    fig.text(0.97, 0.94, "scan t = %d   (%s s)" % (t, ("%.1f" % (t / 10)).replace(".", ",")),
             fontsize=13, color=MUTED, va="center", ha="right")
    fig.text(0.03, 0.84, "Image de profondeur r(t)  (proche = clair)", fontsize=12, color=MUTED, va="center")
    fig.text(0.03, 0.42, "Événements : |Δr| / r > %d %%" % round(100 * args.threshold), fontsize=12, color=MUTED,
             va="center")
    fig.text(0.42, 0.42, "●", color=RED, fontsize=14, va="center")
    fig.text(0.435, 0.42, "ON : se rapproche", fontsize=12, color=MUTED, va="center")
    fig.text(0.6, 0.42, "●", color=BLUE, fontsize=14, va="center")
    fig.text(0.615, 0.42, "OFF : s'éloigne", fontsize=12, color=MUTED, va="center")

  anim = FuncAnimation(fig, draw, frames=len(frames))
  out = os.path.join(HERE, "lidar_events_%d-%d%s.gif" % (frames[0], frames[-1], "" if args.gap == 1 else "_g%d" % args.gap))
  anim.save(out, writer=PillowWriter(fps=args.fps))
  print("written:", out)


if __name__ == "__main__":
  main()
