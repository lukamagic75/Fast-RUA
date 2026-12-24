#!/usr/bin/env bash
set -euo pipefail
FAST_RUA_SPARK="${FAST_RUA_SPARK:-${FAST_RUA_ROOT:-$(pwd)}}"
[ -f "$FAST_RUA_SPARK/env.sh" ] && source "$FAST_RUA_SPARK/env.sh"
echo "[install_sam3] start $(date '+%F %T')"
[ -x "$FAST_RUA_SPARK/envs/sam3/bin/python" ] || uv venv --python python3.12 "$FAST_RUA_SPARK/envs/sam3"
uv pip install --python "$FAST_RUA_SPARK/envs/sam3/bin/python" \
  --index-strategy unsafe-best-match \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu130 \
  "torch==2.13.0+cu130" "torchvision==0.28.0+cu130" \
  "timm>=1.0.17" "ftfy==6.1.1" "iopath>=0.1.10" "numpy>=1.26,<2" \
  "einops" "pillow" "opencv-python-headless" "regex" "tqdm" "typing_extensions" \
  "huggingface_hub" "setuptools" "wheel"
uv pip install --python "$FAST_RUA_SPARK/envs/sam3/bin/python" \
  --no-build-isolation --no-deps "$FAST_RUA_SPARK/sam3_repo"
"$FAST_RUA_SPARK/envs/sam3/bin/python" -c "import torch, torchvision, timm, sam3; print('SAM3_ENV_OK', torch.__version__, torch.version.cuda, timm.__version__, sam3.__file__)"
echo "[install_sam3] done $(date '+%F %T')"
