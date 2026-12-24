#!/usr/bin/env bash
set -euo pipefail
FAST_RUA_SPARK="${FAST_RUA_SPARK:-${FAST_RUA_ROOT:-$(pwd)}}"
[ -f "$FAST_RUA_SPARK/env.sh" ] && source "$FAST_RUA_SPARK/env.sh"
PY="$FAST_RUA_SPARK/envs/vllm/bin/python"
echo "[download_models] start $(date '+%F %T')"
"$PY" - <<'PY'
import os
from modelscope import snapshot_download

base = os.environ["FAST_RUA_SPARK"] + "/models"
for repo, sub in [
    ("haodong123/Fast-RUA-4B-SFT", "Fast-RUA-4B-SFT"),
    ("haodong123/Fast-RUA-9B-SFT", "Fast-RUA-9B-SFT"),
]:
    out = os.path.join(base, sub)
    print(f"Downloading {repo} -> {out}", flush=True)
    snapshot_download(model_id=repo, local_dir=out)
    print(f"DONE {repo}", flush=True)
PY
echo "[download_models] done $(date '+%F %T')"
