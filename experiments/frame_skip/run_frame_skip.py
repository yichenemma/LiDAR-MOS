#!/usr/bin/env python3
# Brief: one LiDAR-MOS frame-skipping experiment = residual generation -> SalsaNext training
#        -> inference on the validation split -> point-wise evaluation, for a given frame gap.
#
#   python experiments/frame_skip/run_frame_skip.py --gap 4
#
# Residual image i is computed against scan t - i * gap (gap 1 = the paper's setup).
# Training and inference use the same gap. Everything for a run lands in
#   experiments/frame_skip/runs/gap<K>_n<N>[_<tag>]/
#       run_config.json   arguments of this run
#       arch_cfg.yaml     SalsaNext config (frame_gap / n_input_scans / epochs filled in)
#       data_cfg.yaml     label mapping + split used for training
#       eval_cfg.yaml     label mapping + split used for evaluation
#       model/            checkpoints (SalsaNext, SalsaNext_valid_best, ...), log.txt, tb/, wandb/
#       predictions/      inferred labels, SemanticKITTI layout
#       eval/scores.txt   iou / precision / recall / f1 of the moving class
#       logs/<step>.log   full console output of each step
#
#   python experiments/frame_skip/run_frame_skip.py --collect   # table of all finished runs
#
# Cross-gap evaluation: score an already trained run on residual images made with other gaps
# (0 = all-zero residuals, i.e. no motion cue). No training; results land in <run>/evalgap<J>/
# (model/ with the checkpoint linked, logs/, eval/scores.txt; predictions are deleted after scoring
# unless --keep-predictions) and in a separate W&B run <run>_eval<J> with config frame_gap / eval_gap.
#
#   python experiments/frame_skip/run_frame_skip.py --gap 1 --tag e30 --eval-gap 0 2 4 8 16 random
#   python experiments/frame_skip/run_frame_skip.py --run reference_authors_model --eval-gap 0 2 4 8 16
#
# Random gaps: --random-gap 1 16 trains with a residual image against scan t - g, g drawn from 1..16
# anew for every training sample (computed on the fly, no residual files); validation and the
# `--eval-gap random` test use one fixed draw per scan (gap 1..16), the same for every model.

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SEMANTIC = os.path.join(REPO, "mos_SalsaNext", "train", "tasks", "semantic")
RUNS = os.environ.get("FRAME_SKIP_RUNS", os.path.join(HERE, "runs"))

sys.path.insert(0, HERE)
from gen_residuals import generate  # noqa: E402

TRAIN_SEQS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]
VALID_SEQS = [8]
STEPS = ["gen", "train", "infer", "eval"]
RANDOM_TEST = [1, 16]  # gap range of `--eval-gap random`


def gap_label(sensor):
  """The gap a model config uses: the fixed frame gap, or 'random<lo>-<hi>'."""
  if sensor.get("random_gap"):
    return "random%d-%d" % tuple(sensor["random_gap"])
  return sensor.get("frame_gap", 1)


def run_name(args):
  if args.random_gap:
    name = "gaprandom%d-%d_n%d" % (args.random_gap[0], args.random_gap[1], args.n_residuals)
  else:
    name = "gap%d_n%d" % (args.gap, args.n_residuals)
  if args.tag:
    name += "_" + args.tag
  if args.subset:
    name += "_subset%d" % args.subset
  return name


def run_step(name, cmd, cwd, log_file, env=None):
  """Run cmd, streaming its output to the console and to log_file."""
  print("\n[%s] %s\n" % (name, " ".join(cmd)), flush=True)
  with open(log_file, "a") as log:
    log.write("$ %s\n" % " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, bufsize=1)
    for line in proc.stdout:
      sys.stdout.write(line)
      log.write(line)
    proc.wait()
  if proc.returncode != 0:
    sys.exit("[%s] failed with exit code %d, see %s" % (name, proc.returncode, log_file))


def write_configs(args, run_dir):
  arch = yaml.safe_load(open(os.path.join(REPO, "mos_SalsaNext", "salsanext_mos.yml")))
  arch["train"]["n_input_scans"] = args.n_residuals
  arch["train"]["residual"] = True
  arch["train"]["max_epochs"] = args.epochs
  arch["train"]["batch_size"] = args.batch_size
  arch["train"]["workers"] = args.workers
  sensor = arch["dataset"]["sensor"]
  sensor["n_input_scans"] = args.n_residuals
  sensor["residual"] = True
  if args.random_gap:
    sensor["random_gap"] = list(args.random_gap)
  else:
    sensor["frame_gap"] = args.gap
  yaml.safe_dump(arch, open(os.path.join(run_dir, "arch_cfg.yaml"), "w"), sort_keys=False)

  split = {"train": args.train_seqs, "valid": args.valid_seqs,
           "test": yaml.safe_load(open(os.path.join(SEMANTIC, "config", "labels",
                                                    "semantic-kitti-mos.yaml")))["split"]["test"]}
  for src, dst in ((os.path.join(SEMANTIC, "config", "labels", "semantic-kitti-mos.yaml"), "data_cfg.yaml"),
                   (os.path.join(REPO, "config", "semantic-kitti-mos.yaml"), "eval_cfg.yaml")):
    cfg = yaml.safe_load(open(src))
    cfg["split"] = split
    yaml.safe_dump(cfg, open(os.path.join(run_dir, dst), "w"), sort_keys=False)


def needed_gaps(args):
  if args.random_gap:
    return []  # computed on the fly by the data loader
  return [(i + 1) * args.gap for i in range(args.n_residuals)]


def make_subset(args, run_dir):
  """Dataset root with only the first args.subset frames of each sequence (symlinks), for testing."""
  root = os.path.join(run_dir, "subset_data")
  for seq in args.train_seqs + args.valid_seqs:
    src = os.path.join(args.data_root, "sequences", "%02d" % seq)
    dst = os.path.join(root, "sequences", "%02d" % seq)
    for f in ("poses.txt", "calib.txt"):
      os.makedirs(dst, exist_ok=True)
      shutil.copy(os.path.join(src, f), dst)
    folders = [("velodyne", ".bin"), ("labels", ".label")] + \
              [("residual_images_%d" % g, ".npy") for g in needed_gaps(args)]
    for folder, ext in folders:
      os.makedirs(os.path.join(dst, folder), exist_ok=True)
      for t in range(args.subset):
        link = os.path.join(dst, folder, "%06d%s" % (t, ext))
        if not os.path.lexists(link):
          os.symlink(os.path.join(src, folder, "%06d%s" % (t, ext)), link)
  return root


def wandb_env(args, run_dir):
  env = dict(os.environ)
  env["WANDB_PROJECT"] = args.wandb_project
  env["WANDB_RUN_GROUP"] = args.wandb_group
  if args.wandb_entity:
    env["WANDB_ENTITY"] = args.wandb_entity
  id_file = os.path.join(run_dir, "model", "wandb_run_id.txt")
  if args.resume and os.path.exists(id_file):
    env["WANDB_RUN_ID"] = open(id_file).read().strip()
    env["WANDB_RESUME"] = "allow"
  return env


def check_wandb_login(python):
  if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
    return
  ok = subprocess.run([python, "-c", "import sys, wandb; sys.exit(0 if wandb.login(prompt=False) else 1)"],
                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode == 0
  if not ok:
    sys.exit("Weights & Biases is not logged in. Run `wandb login` once (or pass --no-wandb).")


def check_gpu(python):
  """train.py silently falls back to the CPU when CUDA is unusable; refuse that."""
  code = ("import sys, torch\n"
          "if not torch.cuda.is_available(): sys.exit('torch.cuda.is_available() is False')\n"
          "x = torch.randn(256, 256, device='cuda'); (x @ x).sum().item()\n"
          "print(torch.cuda.get_device_name(0))")
  r = subprocess.run([python, "-c", code], stdin=subprocess.DEVNULL, capture_output=True, text=True)
  if r.returncode != 0:
    sys.exit("No usable CUDA GPU for %s:\n%s" % (python, (r.stderr or r.stdout).strip().splitlines()[-1]))
  print("training on GPU: %s" % r.stdout.strip())


def read_scores(path):
  scores = yaml.safe_load(open(path))
  return {k: float(v) for k, v in scores.items()}


def trained_epochs(model_dir):
  """Number of finished epochs in model/SalsaNext (the checkpoint written after every epoch)."""
  ckpt = os.path.join(model_dir, "SalsaNext")
  if not os.path.exists(ckpt):
    return 0
  import torch
  return torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"] + 1


def push_final(args):
  """Upload eval/scores.txt of every run into its W&B run summary (e.g. after offline training)."""
  for scores_file in sorted(glob.glob(os.path.join(RUNS, "*", "eval", "scores.txt"))):
    run_dir = os.path.dirname(os.path.dirname(scores_file))
    if os.path.exists(os.path.join(run_dir, "model", "wandb_run_id.txt")):
      log_final_to_wandb(args, run_dir, read_scores(scores_file))
      print("pushed final scores of %s" % os.path.basename(run_dir))


def log_final_to_wandb(args, run_dir, scores):
  import wandb
  run_id = open(os.path.join(run_dir, "model", "wandb_run_id.txt")).read().strip()
  run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, id=run_id, resume="must",
                   dir=os.path.join(run_dir, "model"))
  # the training run is scored with its own gap; eval_gap lets W&B plot it next to the cross-gap runs
  gap = gap_label(trained_arch(run_dir)["dataset"]["sensor"])
  run.config.update({"eval_gap": gap}, allow_val_change=True)
  run.summary.update({"final/" + k: v for k, v in scores.items()})
  run.finish()


def trained_arch(run_dir):
  return yaml.safe_load(open(os.path.join(run_dir, "model", "arch_cfg.yaml")))


def zero_residuals(root, seqs):
  """residual_images_0: every scan gets an all-zero residual image (symlinks to one file)."""
  for seq in seqs:
    d = os.path.join(root, "sequences", "%02d" % seq)
    out = os.path.join(d, "residual_images_0")
    os.makedirs(out, exist_ok=True)
    zero = os.path.join(out, "zero.npy.src")
    if not os.path.exists(zero):
      import numpy as np
      with open(zero + ".tmp", "wb") as f:
        np.save(f, np.zeros((64, 2048), dtype=np.float32))
      os.replace(zero + ".tmp", zero)
    for scan in os.listdir(os.path.join(d, "velodyne")):
      link = os.path.join(out, scan.replace(".bin", ".npy"))
      if not os.path.lexists(link):
        os.symlink("zero.npy.src", link)


def cross_eval(args, run_dir, eval_gap, use_wandb):
  """Score the model of run_dir on residual images made with eval_gap instead of its training gap
  (an int >= 0, or "random" for one fixed random gap in RANDOM_TEST per scan)."""
  model_dir = os.path.join(run_dir, "model")
  if not os.path.exists(os.path.join(model_dir, "SalsaNext_valid_best")):
    sys.exit("%s has no trained model (model/SalsaNext_valid_best); train it first" % run_dir)
  label = "random%d-%d" % tuple(RANDOM_TEST) if eval_gap == "random" else eval_gap
  name = "%s_eval%s" % (os.path.basename(run_dir), label)
  out = os.path.join(run_dir, "evalgap%s" % label)
  scores_file = os.path.join(out, "eval", "scores.txt")
  id_file = os.path.join(out, "wandb_run_id.txt")  # written once the scores are on W&B
  arch = trained_arch(run_dir)
  sensor = arch["dataset"]["sensor"]
  train_gap, n = gap_label(sensor), sensor["n_input_scans"]
  if eval_gap == "random" and n != 1:
    sys.exit("--eval-gap random needs a model with one residual image")

  def log_to_wandb(scores):
    import uuid
    import wandb
    run_id = open(id_file).read().strip() if os.path.exists(id_file) else uuid.uuid4().hex[:8]
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                     name=name, id=run_id, resume="allow", job_type="eval_gap", dir=out,
                     config={"frame_gap": train_gap, "eval_gap": label, "n_input_scans": n,
                             "max_epochs": arch["train"]["max_epochs"], "train_run": os.path.basename(run_dir)})
    run.summary.update({"final/" + k: v for k, v in scores.items()})
    run.finish()
    open(id_file, "w").write(run_id)

  if os.path.exists(scores_file) and not args.overwrite:
    print("%s: already scored (%s), pass --overwrite to redo" % (name, scores_file))
    if use_wandb and not os.path.exists(id_file):
      log_to_wandb(read_scores(scores_file))
    return
  print("\n==== %s: trained with gap %s, evaluated with gap %s ====" % (name, train_gap, label), flush=True)

  if eval_gap == "random":
    pass  # computed on the fly by the data loader
  elif eval_gap == 0:
    zero_residuals(args.data_root, args.valid_seqs)
  else:
    generate(args.data_root, args.valid_seqs, [(i + 1) * eval_gap for i in range(n)], workers=args.gen_workers)

  # infer.py reads the gap from the model folder: same checkpoint, config with the evaluation gap
  eval_model = os.path.join(out, "model")
  pred_dir = os.path.join(out, "predictions")
  log_dir = os.path.join(out, "logs")
  for d in (eval_model, log_dir, os.path.dirname(scores_file)):
    os.makedirs(d, exist_ok=True)
  sensor.pop("random_gap", None)
  if eval_gap == "random":
    sensor["random_gap"] = list(RANDOM_TEST)
  else:
    sensor["frame_gap"] = eval_gap
  yaml.safe_dump(arch, open(os.path.join(eval_model, "arch_cfg.yaml"), "w"), sort_keys=False)
  shutil.copy(os.path.join(model_dir, "data_cfg.yaml"), eval_model)
  ckpt = os.path.join(eval_model, "SalsaNext_valid_best")
  if not os.path.lexists(ckpt):
    os.symlink(os.path.join(model_dir, "SalsaNext_valid_best"), ckpt)

  run_step("infer", [args.python, "infer.py", "-d", args.data_root, "-m", eval_model, "-l", pred_dir,
                     "-s", "valid", "-u", "false"], SEMANTIC, os.path.join(log_dir, "infer.log"))
  for seq in args.valid_seqs:
    n_pred = len(glob.glob(os.path.join(pred_dir, "sequences", "%02d" % seq, "predictions", "*.label")))
    n_scan = len(glob.glob(os.path.join(args.data_root, "sequences", "%02d" % seq, "velodyne", "*.bin")))
    if n_pred != n_scan:
      sys.exit("[infer] seq %02d: %d predictions for %d scans, see %s" % (seq, n_pred, n_scan, log_dir))
  run_step("eval", [args.python, os.path.join(REPO, "utils", "evaluate_mos.py"), "-d", args.data_root,
                    "-p", pred_dir, "-s", "valid", "-b", "numpy", "-dc", eval_cfg(run_dir),
                    "--codalab", os.path.dirname(scores_file)], REPO, os.path.join(log_dir, "eval.log"))
  if not args.keep_predictions:
    shutil.rmtree(pred_dir)  # ~2 GB per evaluation
  scores = read_scores(scores_file)
  print("\n%s: %s" % (name, ", ".join("%s=%.3f" % kv for kv in sorted(scores.items()))))

  if use_wandb:
    log_to_wandb(scores)


def eval_cfg(run_dir):
  """Evaluation config of a run (the authors' model folder has none: use the repo's, split valid = 08)."""
  path = os.path.join(run_dir, "eval_cfg.yaml")
  return path if os.path.exists(path) else os.path.join(REPO, "config", "semantic-kitti-mos.yaml")


def collect():
  def gap_key(g):
    return (0, g, "") if isinstance(g, int) else (1, 0, g)

  rows = []
  for arch_file in sorted(glob.glob(os.path.join(RUNS, "*", "model", "arch_cfg.yaml"))):
    run_dir = os.path.dirname(os.path.dirname(arch_file))
    arch = yaml.safe_load(open(arch_file))
    sensor = arch["dataset"]["sensor"]
    gap = gap_label(sensor)
    scores_files = [(gap, os.path.join(run_dir, "eval", "scores.txt"))]
    for d in glob.glob(os.path.join(run_dir, "evalgap*")):
      suffix = d.rsplit("evalgap", 1)[1]
      eval_gap = int(suffix) if suffix.isdigit() else suffix
      if eval_gap != gap:  # same as the run's own evaluation
        scores_files.append((eval_gap, os.path.join(d, "eval", "scores.txt")))
    for eval_gap, scores_file in sorted(scores_files, key=lambda x: gap_key(x[0])):
      row = {"run": os.path.basename(run_dir), "gap": gap, "eval_gap": eval_gap,
             "n_residuals": sensor["n_input_scans"], "epochs": arch["train"]["max_epochs"]}
      if os.path.exists(scores_file):
        row.update(read_scores(scores_file))
      rows.append(row)
  if not rows:
    print("no runs in %s" % RUNS)
    return
  keys = ["run", "gap", "eval_gap", "n_residuals", "epochs", "iou_moving", "precision_moving", "recall_moving",
          "f1_moving"]
  out = os.path.join(RUNS, "results.csv")
  with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
  print(("{:<28}" + " {:>11}" * 8).format(*keys))
  for r in rows:
    print(("{:<28}" + " {:>11}" * 4 + " {:>11.3f}" * 4).format(*[r.get(k, float("nan")) for k in keys]))
  print("\nwritten to %s" % out)


def main():
  global RUNS
  parser = argparse.ArgumentParser(description="LiDAR-MOS frame-skipping experiment (SalsaNext)")
  parser.add_argument("--gap", type=int, help="frames skipped between compared scans (1 = paper setup)")
  parser.add_argument("--random-gap", type=int, nargs=2, metavar=("LO", "HI"),
                      help="instead of --gap: a random gap in LO..HI per training sample (one residual image)")
  parser.add_argument("--run", help="with --eval-gap: an existing run folder in --runs-dir, e.g. reference_authors_model")
  parser.add_argument("--n-residuals", type=int, default=1,
                      help="residual images per scan; residual i uses scan t - i*gap (paper best: 8)")
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--batch-size", type=int, default=8, help="8 = the released pretrained model")
  parser.add_argument("--workers", type=int, default=int(os.environ.get("FRAME_SKIP_WORKERS", 8)),
                      help="dataloader workers (env FRAME_SKIP_WORKERS)")
  parser.add_argument("--gen-workers", type=int, default=16, help="processes for residual generation")
  parser.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
  parser.add_argument("--eval-gap", nargs="+", default=None,
                      help="only evaluate the already trained run on these gaps' residuals "
                           "(0 = no motion cue, random = a fixed random gap 1..16 per scan)")
  parser.add_argument("--keep-predictions", action="store_true", help="keep the --eval-gap predictions")
  parser.add_argument("--tag", default="", help="suffix for the run name, e.g. seed1")
  parser.add_argument("--data-root", default=os.path.join(REPO, "data", "semantic_kitti"))
  parser.add_argument("--train-seqs", type=int, nargs="+", default=TRAIN_SEQS)
  parser.add_argument("--valid-seqs", type=int, nargs="+", default=VALID_SEQS)
  parser.add_argument("--subset", type=int, default=0, help="only the first N frames per sequence (testing)")
  parser.add_argument("--resume", action="store_true", help="continue training from model/SalsaNext")
  parser.add_argument("--auto-resume", action="store_true",
                      help="resume if a checkpoint exists, skip training if all epochs are done (for cluster jobs)")
  parser.add_argument("--runs-dir", default=RUNS, help="where run folders go (env FRAME_SKIP_RUNS)")
  parser.add_argument("--overwrite", action="store_true", help="delete an existing run with the same name")
  parser.add_argument("--no-wandb", action="store_true")
  parser.add_argument("--wandb-project", default="lidar-mos-frame-skip")
  parser.add_argument("--wandb-entity", default=None)
  parser.add_argument("--wandb-group", default="frame_skip")
  parser.add_argument("--python", default=sys.executable, help="interpreter for the SalsaNext scripts")
  parser.add_argument("--collect", action="store_true", help="summarize all runs into runs/results.csv")
  parser.add_argument("--push-final", action="store_true",
                      help="upload every run's eval/scores.txt to its W&B run (after `wandb sync`)")
  args = parser.parse_args()

  RUNS = os.path.abspath(args.runs_dir)
  if args.collect:
    collect()
    return
  if args.push_final:
    push_final(args)
    return
  if args.eval_gap is not None:
    try:
      args.eval_gap = [g if g == "random" else int(g) for g in args.eval_gap]
    except ValueError:
      parser.error("--eval-gap takes gaps >= 0 or 'random'")
    if args.subset or any(g != "random" and g < 0 for g in args.eval_gap):
      parser.error("--eval-gap takes gaps >= 0 or 'random' and does not work with --subset")
  if args.run and args.eval_gap is None:
    parser.error("--run only works with --eval-gap")
  if not args.run:
    if (args.gap is None) == (args.random_gap is None):
      parser.error("give either --gap or --random-gap")
    if args.gap is not None and args.gap < 1:
      parser.error("--gap must be >= 1")
    if args.random_gap and not (1 <= args.random_gap[0] <= args.random_gap[1]):
      parser.error("--random-gap needs 1 <= LO <= HI")
    if args.random_gap and args.n_residuals != 1:
      parser.error("--random-gap supports --n-residuals 1 only")
  args.data_root = os.path.abspath(args.data_root)
  use_wandb = not args.no_wandb

  run_dir = os.path.join(RUNS, args.run or run_name(args))
  model_dir = os.path.join(run_dir, "model")
  pred_dir = os.path.join(run_dir, "predictions")
  eval_dir = os.path.join(run_dir, "eval")
  log_dir = os.path.join(run_dir, "logs")

  if args.eval_gap is not None:
    check_gpu(args.python)
    if use_wandb:
      check_wandb_login(args.python)
    for eval_gap in args.eval_gap:
      cross_eval(args, run_dir, eval_gap, use_wandb)
    return

  if args.auto_resume and "train" in args.steps and os.path.exists(os.path.join(model_dir, "SalsaNext")):
    done = trained_epochs(model_dir)
    if done >= args.epochs:
      print("training already finished (%d/%d epochs)" % (done, args.epochs))
      args.steps = [s for s in args.steps if s != "train"]
    else:
      print("resuming training after epoch %d/%d" % (done, args.epochs))
      args.resume = True
  elif args.auto_resume and "train" in args.steps and os.path.exists(model_dir):
    args.overwrite = True  # killed before the first epoch finished: start over
  if "train" in args.steps and os.path.exists(model_dir) and not args.resume:
    if not args.overwrite:
      sys.exit("%s already has a trained model; pass --resume to continue it or --overwrite to restart"
               % run_dir)
    shutil.rmtree(run_dir)
  os.makedirs(log_dir, exist_ok=True)
  json.dump(vars(args), open(os.path.join(run_dir, "run_config.json"), "w"), indent=2)
  write_configs(args, run_dir)
  if "train" in args.steps or "infer" in args.steps:
    check_gpu(args.python)
  if use_wandb and ("train" in args.steps or "eval" in args.steps):
    check_wandb_login(args.python)

  # 1. residual images for every gap this run needs, on train + valid sequences
  if "gen" in args.steps:
    generate(args.data_root, args.train_seqs + args.valid_seqs, needed_gaps(args),
             workers=args.gen_workers, max_frames=args.subset or None)

  data_root = make_subset(args, run_dir) if args.subset else args.data_root

  # 2. training (best model on the validation split is kept as SalsaNext_valid_best)
  if "train" in args.steps:
    cmd = [args.python, "train.py", "-d", data_root, "-ac", os.path.join(run_dir, "arch_cfg.yaml"),
           "-dc", os.path.join(run_dir, "data_cfg.yaml"), "-n", run_name(args),
           "-u", "false", "--wandb", str(use_wandb).lower()]
    # train.py only starts from scratch with an explicit empty -p (as train.sh does)
    cmd += ["-p", model_dir] if args.resume else ["-l", model_dir, "--exact_log", "-p", ""]
    run_step("train", cmd, SEMANTIC, os.path.join(log_dir, "train.log"), wandb_env(args, run_dir))
    # train.py exits with 0 on most errors, so check that it produced a model
    if not os.path.exists(os.path.join(model_dir, "SalsaNext_valid_best")):
      sys.exit("[train] no model/SalsaNext_valid_best was written, see %s" % os.path.join(log_dir, "train.log"))

  # 3. inference on the validation split with the same gap (read from model/arch_cfg.yaml)
  if "infer" in args.steps:
    cmd = [args.python, "infer.py", "-d", data_root, "-m", model_dir, "-l", pred_dir, "-s", "valid",
           "-u", "false"]
    run_step("infer", cmd, SEMANTIC, os.path.join(log_dir, "infer.log"))
    for seq in args.valid_seqs:
      n_pred = len(glob.glob(os.path.join(pred_dir, "sequences", "%02d" % seq, "predictions", "*.label")))
      n_scan = len(glob.glob(os.path.join(data_root, "sequences", "%02d" % seq, "velodyne", "*.bin")))
      if n_pred != n_scan:
        sys.exit("[infer] seq %02d: %d predictions for %d scans, see %s"
                 % (seq, n_pred, n_scan, os.path.join(log_dir, "infer.log")))

  # 4. point-wise evaluation of the moving class
  if "eval" in args.steps:
    os.makedirs(eval_dir, exist_ok=True)
    cmd = [args.python, os.path.join(REPO, "utils", "evaluate_mos.py"), "-d", data_root, "-p", pred_dir,
           "-s", "valid", "-b", "numpy", "-dc", os.path.join(run_dir, "eval_cfg.yaml"), "--codalab", eval_dir]
    run_step("eval", cmd, REPO, os.path.join(log_dir, "eval.log"))
    scores = read_scores(os.path.join(eval_dir, "scores.txt"))
    print("\n%s: %s" % (run_name(args), ", ".join("%s=%.3f" % kv for kv in sorted(scores.items()))))
    if use_wandb and os.environ.get("WANDB_MODE") not in ("offline", "disabled") and \
        os.path.exists(os.path.join(model_dir, "wandb_run_id.txt")):
      log_final_to_wandb(args, run_dir, scores)


if __name__ == "__main__":
  main()
