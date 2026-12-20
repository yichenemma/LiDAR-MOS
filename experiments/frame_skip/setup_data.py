#!/usr/bin/env python3
# Brief: download SemanticKITTI (sequences 00-10, the LiDAR-MOS train/valid split) into
#        <root>/sequences/XX/{velodyne,labels,poses.txt,calib.txt,times.txt}
#
# - labels + SuMa poses: semantic-kitti.org data_odometry_labels.zip (~179 MB)
# - calib:               KITTI data_odometry_calib.zip (~1 MB)
# - scans:               KITTI data_odometry_velodyne.zip (80 GB); only the requested
#                        sequences are pulled with HTTP range requests (~43 GB for 00-10)
#
# Re-running is safe: files that already exist with the right size are skipped.
# The data is licensed CC BY-NC-SA 3.0 (KITTI / SemanticKITTI).

import argparse
import os
import re
import socket
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from remotezip import RemoteZip
from tqdm import tqdm

LABELS_URL = "http://www.semantic-kitti.org/assets/data_odometry_labels.zip"
CALIB_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_calib.zip"
VELODYNE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"

# number of scans per sequence in KITTI odometry
SEQ_LENGTHS = {0: 4541, 1: 1101, 2: 4661, 3: 801, 4: 271, 5: 2761,
               6: 1101, 7: 1101, 8: 4071, 9: 1591, 10: 1201}

MEMBER_RE = re.compile(r"sequences/(\d\d)/(.+)$")

# a stalled S3 connection otherwise blocks forever; on timeout the script fails and a re-run resumes
socket.setdefaulttimeout(120)


def target_path(root, member, seqs):
  """Map a zip member like dataset/sequences/08/labels/000000.label to its local path,
  or None if it belongs to a sequence we don't want (or is a directory)."""
  m = MEMBER_RE.search(member)
  if m is None or member.endswith("/") or int(m.group(1)) not in seqs:
    return None
  return os.path.join(root, "sequences", m.group(1), m.group(2))


def download(url, dst):
  if os.path.exists(dst):
    return
  tmp = dst + ".part"
  with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
    total = int(r.headers.get("Content-Length", 0))
    with tqdm(total=total, unit="B", unit_scale=True, desc=os.path.basename(dst)) as bar:
      while True:
        chunk = r.read(1 << 20)
        if not chunk:
          break
        f.write(chunk)
        bar.update(len(chunk))
  os.replace(tmp, dst)


def extract_local(zip_path, root, seqs):
  n = 0
  with zipfile.ZipFile(zip_path) as z:
    for info in z.infolist():
      dst = target_path(root, info.filename, seqs)
      if dst is None or (os.path.exists(dst) and os.path.getsize(dst) == info.file_size):
        continue
      os.makedirs(os.path.dirname(dst), exist_ok=True)
      with z.open(info) as src, open(dst, "wb") as out:
        out.write(src.read())
      n += 1
  print("extracted %d files from %s" % (n, os.path.basename(zip_path)))


def fetch_velodyne(root, seqs, threads):
  with RemoteZip(VELODYNE_URL) as z:
    todo = []
    for info in z.infolist():
      dst = target_path(root, info.filename, seqs)
      if dst is None or (os.path.exists(dst) and os.path.getsize(dst) == info.file_size):
        continue
      todo.append((info.filename, dst))
  print("velodyne: %d scans to fetch" % len(todo))
  if not todo:
    return

  # one RemoteZip (HTTP session) per chunk of work
  chunks = [todo[i::threads] for i in range(threads)]

  def worker(chunk, bar):
    with RemoteZip(VELODYNE_URL) as z:
      for name, dst in chunk:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        with z.open(name) as src, open(tmp, "wb") as out:
          out.write(src.read())
        os.replace(tmp, dst)
        bar.update(1)

  with tqdm(total=len(todo), desc="velodyne") as bar, ThreadPoolExecutor(threads) as ex:
    for fut in as_completed([ex.submit(worker, c, bar) for c in chunks]):
      fut.result()


def check(root, seqs):
  ok = True
  for s in seqs:
    d = os.path.join(root, "sequences", "%02d" % s)
    n_scan = len(os.listdir(os.path.join(d, "velodyne"))) if os.path.isdir(os.path.join(d, "velodyne")) else 0
    n_lab = len(os.listdir(os.path.join(d, "labels"))) if os.path.isdir(os.path.join(d, "labels")) else 0
    files = all(os.path.exists(os.path.join(d, f)) for f in ("poses.txt", "calib.txt"))
    good = n_scan == n_lab == SEQ_LENGTHS[s] and files
    ok &= good
    print("seq %02d: %5d scans, %5d labels, poses+calib %s  %s"
          % (s, n_scan, n_lab, "ok" if files else "MISSING", "OK" if good else "INCOMPLETE"))
  return ok


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", default="data/semantic_kitti", help="dataset root (contains sequences/)")
  parser.add_argument("--seqs", type=int, nargs="+", default=list(SEQ_LENGTHS), help="sequences to fetch")
  parser.add_argument("--threads", type=int, default=8, help="parallel HTTP connections for scans")
  parser.add_argument("--check", action="store_true", help="only check what is on disk")
  args = parser.parse_args()

  if not args.check:
    dl = os.path.join(args.root, "_downloads")
    os.makedirs(dl, exist_ok=True)
    for url in (LABELS_URL, CALIB_URL):
      zip_path = os.path.join(dl, os.path.basename(url))
      download(url, zip_path)
      extract_local(zip_path, args.root, set(args.seqs))
    fetch_velodyne(args.root, set(args.seqs), args.threads)

  sys.exit(0 if check(args.root, args.seqs) else 1)
