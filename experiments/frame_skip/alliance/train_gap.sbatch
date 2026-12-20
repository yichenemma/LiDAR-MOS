#!/bin/bash
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
# One frame-skip run (residuals -> train -> infer -> eval) on one H100. Submit it with
# submit_sweep.sh, which sets the variables below. 15 min before the time limit the job
# queues a continuation of itself; the continuation resumes from the last finished epoch
# (model/SalsaNext) and, once all epochs are done, runs inference and evaluation.
#
# Required env: GAP ACCOUNT REPO JOB_SCRIPT
# Optional env: DATA_TAR RUNS_DIR ENV_DIR EPOCHS EXTRA_ARGS
set -uo pipefail
: "${GAP:?}" "${ACCOUNT:?}" "${REPO:?}" "${JOB_SCRIPT:?}"
SCRATCH="${SCRATCH:-$HOME/scratch}"
DATA_TAR="${DATA_TAR:-$SCRATCH/semantic_kitti.tar}"
RUNS_DIR="${RUNS_DIR:-$SCRATCH/lidar-mos-runs}"
ENV_DIR="${ENV_DIR:-$HOME/envs/lidar-mos}"

resubmitted=0
resubmit() {
  [ "$resubmitted" = 1 ] && return
  resubmitted=1
  echo "$(date) time limit close: queueing continuation of $SLURM_JOB_NAME"
  local job_id="$SLURM_JOB_ID" job_name="$SLURM_JOB_NAME"
  # drop this job's SLURM_* variables so they don't leak into the new job's settings
  ( for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
    sbatch --account="$ACCOUNT" --job-name="$job_name" --output="$RUNS_DIR/slurm-%x-%j.out" \
      --dependency="afterany:$job_id" --export=ALL "$JOB_SCRIPT" )
}
trap resubmit USR1

source "$REPO/experiments/frame_skip/alliance/modules.sh"
source "$ENV_DIR/bin/activate"
export WANDB_MODE=offline  # compute nodes have no internet; sync_wandb.sh uploads later

echo "$(date) job $SLURM_JOB_ID on $(hostname), gap $GAP"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "$(date) unpacking $DATA_TAR to $SLURM_TMPDIR ($(df -h --output=avail "$SLURM_TMPDIR" | tail -1) free)"
tar -xf "$DATA_TAR" -C "$SLURM_TMPDIR" || exit 1

# run in the background so the USR1 trap can fire while it runs
python -u "$REPO/experiments/frame_skip/run_frame_skip.py" --gap "$GAP" --auto-resume \
  --data-root "$SLURM_TMPDIR/semantic_kitti" --runs-dir "$RUNS_DIR" \
  --workers 12 --gen-workers "$SLURM_CPUS_PER_TASK" ${EPOCHS:+--epochs "$EPOCHS"} ${EXTRA_ARGS:-} &
pid=$!
wait "$pid"; status=$?
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; status=$?; done  # wait was interrupted by USR1
echo "$(date) run_frame_skip.py exited with $status"
exit "$status"
