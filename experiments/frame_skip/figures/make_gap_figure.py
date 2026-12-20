#!/usr/bin/env python3
# Brief: slide figures explaining the frame gap ("écart") on one scan of sequence 08.
#
# Bird's-eye view of the current scan t with the earlier scan t - g aligned into its frame
# (static structure overlaps, moving objects appear twice), plus the residual image of that gap.
#   python experiments/frame_skip/figures/make_gap_figure.py   # -> ecart_<frame>.gif and ecart_<frame>.png here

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
from gen_residuals import lidar_poses  # noqa: E402

GRAY, RED, BLUE = "#a3a29c", "#e34948", "#2a78d6"
INK, MUTED = "#0b0b0b", "#52514e"
W = 2048  # range image width


def load_scan(seq_dir, t):
  return np.fromfile(os.path.join(seq_dir, "velodyne", "%06d.bin" % t), dtype=np.float32).reshape(-1, 4)[:, :3]


def load_moving(seq_dir, t):
  return (np.fromfile(os.path.join(seq_dir, "labels", "%06d.label" % t), dtype=np.uint32) & 0xFFFF) >= 250


def aligned_moving(seq_dir, poses, t, g):
  """Moving points of scan t - g expressed in the frame of scan t (static ones overlap scan t once aligned)."""
  pts = load_scan(seq_dir, t - g)[load_moving(seq_dir, t - g)]
  T = np.linalg.inv(poses[t]) @ poses[t - g]
  return pts @ T[:3, :3].T + T[:3, 3]


def residual_crop(seq_dir, t, g, center_col, half):
  img = np.load(os.path.join(seq_dir, "residual_images_%d" % g, "%06d.npy" % t))
  cols = np.arange(center_col - half, center_col + half) % W
  return img[:, cols]


def bev(ax, cur, moving, old, extent):
  ax.scatter(cur[~moving, 0], cur[~moving, 1], s=0.15, c=GRAY, linewidths=0, rasterized=True)
  ax.scatter(cur[moving, 0], cur[moving, 1], s=0.8, c=RED, linewidths=0, rasterized=True)
  # earlier positions on top, semi-transparent: slow movers overlap their current position
  ax.scatter(old[:, 0], old[:, 1], s=0.8, c=BLUE, alpha=0.55, linewidths=0, rasterized=True)
  ax.plot(0, 0, marker=(3, 0, -90), ms=9, color=INK)  # sensor, pointing forward (+x)
  ax.set_xlim(extent[0], extent[1])
  ax.set_ylim(extent[2], extent[3])
  ax.set_aspect("equal")
  ax.set_xticks([])
  ax.set_yticks([])
  for s in ax.spines.values():
    s.set_visible(False)


def legend(fig, y):
  items = [(GRAY, "Scan courant (t)"), (RED, "Objets mobiles (t)"), (BLUE, "Objets mobiles (t − g), recalés")]
  em = 1.0 / fig.get_figwidth()  # ~1 inch of text per 9 characters at 11 pt
  x = 0.04
  for color, text in items:
    fig.text(x, y, "●", color=color, fontsize=13, va="center")
    fig.text(x + 0.2 * em, y, text, color=MUTED, fontsize=11, va="center")
    x += (0.6 + len(text) / 9.0) * em


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default=os.path.join(REPO, "data", "semantic_kitti"))
  ap.add_argument("--seq", default="08")
  ap.add_argument("--frame", type=int, default=46)
  ap.add_argument("--extent", type=float, nargs=4, default=[-22, 34, -20, 20], help="BEV xmin xmax ymin ymax (m)")
  args = ap.parse_args()

  seq_dir = os.path.join(args.root, "sequences", args.seq)
  poses = lidar_poses(seq_dir)
  t = args.frame
  cur, moving = load_scan(seq_dir, t), load_moving(seq_dir, t)
  # center the residual crop on the moving objects (column of their mean azimuth)
  az = np.arctan2(cur[moving, 1].mean(), cur[moving, 0].mean())
  center_col, half = int(0.5 * (1 - az / np.pi) * W), 320
  gaps = [1, 2, 4, 8, 16]
  olds = {g: aligned_moving(seq_dir, poses, t, g) for g in gaps}

  # GIF: one frame per gap
  fig = plt.figure(figsize=(9.6, 5.4), dpi=150, facecolor="white")
  ax_b = fig.add_axes([0.03, 0.27, 0.94, 0.6])
  ax_r = fig.add_axes([0.03, 0.03, 0.94, 0.13])

  def draw(i):
    g = gaps[i]
    ax_b.clear()
    ax_r.clear()
    for txt in list(fig.texts):
      txt.remove()
    bev(ax_b, cur, moving, olds[g], args.extent)
    fig.text(0.04, 0.94, "Écart g = %d  (%s s)" % (g, ("%.1f" % (g / 10)).replace(".", ",")),
             fontsize=17, color=INK, va="center")
    fig.text(0.04, 0.2, "Image résiduelle |r(t) − r(t − g)| / r(t)", fontsize=11, color=MUTED, va="center")
    legend(fig, 0.94 - 0.055)
    ax_r.imshow(np.clip(residual_crop(seq_dir, t, g, center_col, half), 0, 1), cmap="magma", vmin=0, vmax=1,
                aspect="auto", interpolation="nearest")
    ax_r.axis("off")

  anim = FuncAnimation(fig, draw, frames=len(gaps))
  gif = os.path.join(HERE, "ecart_%06d.gif" % t)
  anim.save(gif, writer=PillowWriter(fps=0.8))
  plt.close(fig)

  # still: gaps 1 / 8 / 16 side by side
  still = [1, 8, 16]
  fig = plt.figure(figsize=(13.33, 7.5), dpi=150, facecolor="white")
  for k, g in enumerate(still):
    x0 = 0.02 + k * 0.33
    ax = fig.add_axes([x0, 0.33, 0.31, 0.46])
    bev(ax, cur, moving, olds[g], args.extent)
    fig.text(x0 + 0.155, 0.84, "g = %d  (%s s)" % (g, ("%.1f" % (g / 10)).replace(".", ",")),
             fontsize=16, color=INK, ha="center", va="center")
    axr = fig.add_axes([x0, 0.08, 0.31, 0.16])
    axr.imshow(np.clip(residual_crop(seq_dir, t, g, center_col, half), 0, 1), cmap="magma", vmin=0, vmax=1,
               aspect="auto", interpolation="nearest")
    axr.axis("off")
  fig.text(0.02, 0.27, "Image résiduelle |r(t) − r(t − g)| / r(t)", fontsize=11, color=MUTED, va="center")
  legend(fig, 0.96)
  png = os.path.join(HERE, "ecart_%06d.png" % t)
  fig.savefig(png, facecolor="white")
  plt.close(fig)
  print("written:", gif, png)


if __name__ == "__main__":
  main()
