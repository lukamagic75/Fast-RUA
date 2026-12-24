#!/usr/bin/env bash
set -euo pipefail

# Manage Fast-RUA inference services on Spark GB10 (CUDA 13.0, TP=1)
# Usage: spark_serve.sh {start_sam3|start_4b|start_9b|stop_all|status}
FAST_RUA_SPARK="${FAST_RUA_SPARK:-${FAST_RUA_ROOT:-$(pwd)}}"
[ -f "$FAST_RUA_SPARK/env.sh" ] && source "$FAST_RUA_SPARK/env.sh"
[ -f "$FAST_RUA_SPARK/Fast-RUA/harness/config/env.sh" ] && source "$FAST_RUA_SPARK/Fast-RUA/harness/config/env.sh"

REPO="$FAST_RUA_SPARK/Fast-RUA"
PY_VLLM="$FAST_RUA_SPARK/envs/vllm/bin/python"
LOG="$FAST_RUA_SPARK/logs/serve"
RUN="$FAST_RUA_SPARK/runs/serve"
mkdir -p "$LOG" "$RUN"

wait_health() {
  local url="$1" name="$2"
  for i in $(seq 1 300); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "[spark_serve] $name healthy ($url)"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: $name failed health check ($url)" >&2
  return 1
}

cmd="${1:-status}"
case "$cmd" in
  start_sam3)
    if curl -fsS "http://127.0.0.1:18300/health" >/dev/null 2>&1; then
      echo "[spark_serve] sam3 already healthy on 18300"
      exit 0
    fi
    bash "$REPO/harness/scripts/sam3_service.sh" start 0 18300
    ;;
  start_4b)
    if ! curl -fsS "http://127.0.0.1:18081/health" >/dev/null 2>&1; then
      CUDA_VISIBLE_DEVICES=0 PORT=18081 TP_SIZE=1 SERVED_NAME="Fast-RUA-4B-SFT" \
        MODEL_PATH="$FAST_RUA_SPARK/models/Fast-RUA-4B-SFT" \
        PYTHON_BIN="$PY_VLLM" \
        MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}" \
        MAX_IMAGES="${MAX_IMAGES:-20}" GPU_MEM_UTIL="${GPU_MEM_UTIL_4B:-0.25}" \
        bash "$REPO/serving/serve_vllm.sh" > "$LOG/vllm_4b.log" 2>&1 < /dev/null &
      echo $! > "$LOG/vllm_4b.pid"
      wait_health "http://127.0.0.1:18081/health" "vllm-4b"
    fi
    if ! curl -fsS "http://127.0.0.1:18091/" >/dev/null 2>&1; then
      "$PY_VLLM" "$REPO/serving/local_gateway.py" \
        --port 18091 --model "Fast-RUA-4B-SFT" \
        --upstream "http://127.0.0.1:18081/v1/chat/completions" \
        --records-dir "$RUN/gw_4b" --temperature 0.0 --top-p 1.0 \
        > "$LOG/gw_4b.log" 2>&1 < /dev/null &
      echo $! > "$LOG/gw_4b.pid"
      wait_health "http://127.0.0.1:18091/" "gw-4b"
    fi
    ;;
  start_9b)
    if ! curl -fsS "http://127.0.0.1:18080/health" >/dev/null 2>&1; then
      CUDA_VISIBLE_DEVICES=0 PORT=18080 TP_SIZE=1 SERVED_NAME="Fast-RUA-9B-SFT" \
        MODEL_PATH="$FAST_RUA_SPARK/models/Fast-RUA-9B-SFT" \
        PYTHON_BIN="$PY_VLLM" \
        MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}" \
        MAX_IMAGES="${MAX_IMAGES:-20}" GPU_MEM_UTIL="${GPU_MEM_UTIL_9B:-0.40}" \
        bash "$REPO/serving/serve_vllm.sh" > "$LOG/vllm_9b.log" 2>&1 < /dev/null &
      echo $! > "$LOG/vllm_9b.pid"
      wait_health "http://127.0.0.1:18080/health" "vllm-9b"
    fi
    if ! curl -fsS "http://127.0.0.1:18090/" >/dev/null 2>&1; then
      "$PY_VLLM" "$REPO/serving/local_gateway.py" \
        --port 18090 --model "Fast-RUA-9B-SFT" \
        --upstream "http://127.0.0.1:18080/v1/chat/completions" \
        --records-dir "$RUN/gw_9b" --temperature 0.0 --top-p 1.0 \
        > "$LOG/gw_9b.log" 2>&1 < /dev/null &
      echo $! > "$LOG/gw_9b.pid"
      wait_health "http://127.0.0.1:18090/" "gw-9b"
    fi
    ;;
  stop_all)
    for pf in "$LOG"/*.pid; do
      [ -f "$pf" ] || continue
      kill "$(cat "$pf")" 2>/dev/null || true
      rm -f "$pf"
    done
    pkill -f "[v]llm.entrypoints" 2>/dev/null || true
    pkill -f "[l]ocal_gateway.py" 2>/dev/null || true
    bash "$REPO/harness/scripts/sam3_service.sh" stop 18300 || true
    ;;
  status)
    for p in 18300 18081 18091 18080 18090; do
      if curl -fsS "http://127.0.0.1:$p/health" >/dev/null 2>&1 || curl -fsS "http://127.0.0.1:$p/" >/dev/null 2>&1; then
        echo "port $p: UP"
      else
        echo "port $p: DOWN"
      fi
    done
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
    ;;
  *)
    echo "Usage: $0 {start_sam3|start_4b|start_9b|stop_all|status}" >&2
    exit 2
    ;;
esac
