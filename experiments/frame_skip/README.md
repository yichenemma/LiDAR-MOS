# Frame-skipping study (temporal sparsity vs. MOS accuracy)

Retrains SalsaNext-MOS with residual images computed against scan `t - gap` instead of
`t - 1`, and evaluates with the same gap. `gap = 1` reproduces the paper's setup.

## One-time setup

```bash
conda activate lidar-mos
wandb login                                   # paste your API key from wandb.ai/authorize
python experiments/frame_skip/setup_data.py   # SemanticKITTI seqs 00-10 -> data/semantic_kitti
```

## Run

```bash
# one gap
python experiments/frame_skip/run_frame_skip.py --gap 4

# several gaps in a row, then a summary table (runs/results.csv)
experiments/frame_skip/run_sweep.sh 1 2 4 8

# quick end-to-end test on 30 frames per sequence, 1 epoch, no W&B
python experiments/frame_skip/run_frame_skip.py --gap 2 --subset 30 --epochs 1 --no-wandb
```

Useful flags: `--n-residuals N` (residual i uses `t - i*gap`; the paper's best model uses 8),
`--epochs`, `--tag seed1` (repeat a setting), `--resume` (continue an interrupted training),
`--steps infer eval` (re-run only some steps), `--collect` (summary table only).

## Outputs

`runs/gap<K>_n<N>[_<tag>]/`: configs, `model/` (checkpoints, `log.txt`, TensorBoard `tb/`),
`predictions/`, `eval/scores.txt` (moving IoU / precision / recall / F1), `logs/` (console output).

W&B project `lidar-mos-frame-skip`, group `frame_skip`: per-epoch train/valid loss, accuracy,
IoU and range-image precision/recall per class; the final point-wise scores are in each run's
summary under `final/*`. Plot `final/iou_moving` against `frame_gap` across runs.

## Alliance Canada (Rorqual / Fir / Nibi, H100)

Scripts in `alliance/`. Compute nodes have no internet, so W&B runs offline and is synced
from the login node afterwards. Jobs run in 24 h chunks and queue their own continuation
15 min before the limit; training resumes from the last finished epoch.

```bash
# 1. on your workstation: pack the dataset (~44 GB) and copy it + the code to the cluster
#    (streams the tar over ssh, no local copy needed)
experiments/frame_skip/alliance/pack_data.sh - | ssh yichenwu@nibi.alliancecan.ca 'cat > scratch/semantic_kitti.tar'
rsync -av --exclude data --exclude data_odometry_color --exclude experiments/frame_skip/runs \
  ./ yichenwu@nibi.alliancecan.ca:LiDAR-MOS/

# 2. on the login node, once
cd ~/LiDAR-MOS
bash experiments/frame_skip/alliance/setup_env.sh
source ~/envs/lidar-mos/bin/activate && wandb login

# 3. submit (one job chain per gap); EPOCHS defaults to run_frame_skip.py's --epochs
EPOCHS=150 experiments/frame_skip/alliance/submit_sweep.sh --account def-yourpi 1 2 4 8
squeue -u $USER                                  # job status
tail -f ~/scratch/lidar-mos-runs/slurm-mos-gap1-*.out

# 4. whenever you want the results in W&B (and runs/results.csv)
experiments/frame_skip/alliance/sync_wandb.sh
```

Runs land in `~/scratch/lidar-mos-runs/` (scratch is purged after 60 days of no use; copy
finished `model/` and `eval/` folders to `~/projects/...` to keep them).

## Notes

- Every gap keeps all training frames; only the comparison scan changes. The first `gap`
  frames of each sequence get an all-zero residual image (as in the original code).
- Residual images take ~12 GB per gap for seqs 00-10 (`data/semantic_kitti/sequences/*/residual_images_<gap>`).
  `DELETE_RESIDUALS=1 run_sweep.sh ...` removes them after each run.
- Training is not seeded; use `--tag seed<k>` to repeat a gap if differences are small.
