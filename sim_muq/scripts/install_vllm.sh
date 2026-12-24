#!/usr/bin/env bash
set -euo pipefail
FAST_RUA_SPARK="${FAST_RUA_SPARK:-${FAST_RUA_ROOT:-$(pwd)}}"
[ -f "$FAST_RUA_SPARK/env.sh" ] && source "$FAST_RUA_SPARK/env.sh"
echo "[install_vllm] start $(date '+%F %T')"
uv pip install --python "$FAST_RUA_SPARK/envs/vllm/bin/python" \
  --index-strategy unsafe-best-match \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu130 \
  "vllm==0.28.0" "transformers==5.17.0" "qwen-vl-utils==0.0.14" \
  "flash-linear-attention==0.5.2" "accelerate" "httpx==0.28.1" "modelscope" "huggingface_hub"
"$FAST_RUA_SPARK/envs/vllm/bin/python" -c "import torch, vllm, transformers, fla; print('VLLM_ENV_OK', torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__, fla.__version__)"
echo "[install_vllm] done $(date '+%F %T')"
