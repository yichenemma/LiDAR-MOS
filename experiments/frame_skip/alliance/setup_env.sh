#!/bin/bash
# One-time setup on an Alliance login node (Rorqual / Fir / Nibi): Python virtualenv with
# PyTorch and the LiDAR-MOS dependencies from the Alliance wheelhouse.
#
#   bash experiments/frame_skip/alliance/setup_env.sh
#
# Then, once, so the login node can upload W&B runs later:  source ~/envs/lidar-mos/bin/activate && wandb login
set -euo pipefail

ENV_DIR="${ENV_DIR:-$HOME/envs/lidar-mos}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/modules.sh"

virtualenv --no-download "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch torchvision "numpy<2" scipy pyyaml matplotlib tqdm tensorboard wandb

python - <<'EOF'
import cv2, imp, numpy, scipy, torch, torchvision, wandb, yaml
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| numpy", numpy.__version__,
      "| opencv", cv2.__version__, "| wandb", wandb.__version__)
EOF
echo "environment ready: $ENV_DIR"
