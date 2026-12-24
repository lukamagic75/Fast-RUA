#!/usr/bin/env bash
# 每阶段仅允许创建一次输出目录。单进程执行，仿真与推理均留在 Spark。
set -euo pipefail
cd "${FAST_RUA_ROOT:-$(pwd)}"
umask 027
exp=runs/route_b_20261215
exec 9>"$exp/serial.lock"
flock -n 9
cat EXPERIMENTS.csv
case "${1:-}" in
  dev) seeds=(1 2 3 4 5); manifest="$exp/dev.sha256"; test -e "$exp/preflight/accepted.json" ;;
  blind) seeds=(101 102 103); manifest="$exp/frozen.sha256"; test -e "$exp/dev/accepted.json"; test ! -w Fast-RUA/harness/prompts/muq ;;
  *) exit 64 ;;
esac
phase=$1
test ! -e "$exp/$phase"
sha256sum -c --quiet "$manifest"
if env | grep -q '^RUA_HARNESS_'; then exit 65; fi
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy MUQ_SCENE_XML
source scripts/muq_spark_egl.sh
export RUA_HARNESS_API_KEY_FILE='' OPENAI_API_KEY=local-only
test "$ALLOW_MOTION" = 0
PY="$WORK_DIR/envs/harness/bin/python"
curl -fsS --max-time 10 http://127.0.0.1:18090/ | "$PY" -c 'import json,sys; d=json.load(sys.stdin); assert d["ready"] and d["model"]=="Fast-RUA-9B-SFT" and d["upstream"]=="http://127.0.0.1:18080/v1/chat/completions"'
curl -fsS --max-time 10 http://127.0.0.1:18300/health > /dev/null
test "$(find Fast-RUA/harness/prompts/muq -maxdepth 1 -type f -name '*.md' | wc -l)" = 6
mkdir "$exp/$phase"
out="$WORK_DIR/$exp/$phase"
date -Is > "$out/start.time"
cp EXPERIMENTS.csv "$out/ledger_before.csv"
echo "$$" > "$out/runner.pid"
trap 'rc=$?; date -Is > "$out/finish.time"; echo "$rc" > "$out/exit_code"' EXIT
for task in pair_1 pair_2 pair_3 pair_4; do
    sha256sum -c --quiet "$manifest"
    date -Is > "$out/$task.start"
    "$PY" -u scripts/05_run_muq_eval.py --task "$task" --seeds "${seeds[@]}" \
        --api-base http://127.0.0.1:18090/v1 --model Fast-RUA-9B-SFT \
        --sam3-url http://127.0.0.1:18300 --egl 0 --env-file "$WORK_DIR/scripts/muq_spark_egl.sh" \
        --config "$WORK_DIR/Fast-RUA/harness/config/benches.yml" --out "$out/$task" \
        >"$out/$task.log" 2>&1
    date -Is > "$out/$task.finish"
done
sha256sum -c --quiet "$manifest"
test "$(find "$out" -mindepth 4 -maxdepth 4 -name result.json -type f | wc -l)" -eq "$((4 * ${#seeds[@]}))"
