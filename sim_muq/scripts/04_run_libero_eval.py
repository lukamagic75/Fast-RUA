#!/usr/bin/env python3
"""Run LIBERO 400 episodes (4 suites x t0..t9 x seed 40..49) via rua_harness.benches.run and summarize."""
import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def run_one(args_tuple):
    idx, total, suite, task_idx, seed, cmd_base, out_dir = args_tuple
    task = f"{suite}_t{task_idx}"
    ep_dir = out_dir / suite / f"{task}_s{seed}"
    result_json = ep_dir / "result.json"
    if result_json.is_file():
        try:
            data = json.loads(result_json.read_text())
            if data.get("end") not in ("error", "gateway_error", None):
                return task, seed, "cached", data
        except Exception:
            pass
    ep_dir.mkdir(parents=True, exist_ok=True)
    log_file = ep_dir / "runner.log"
    cmd = cmd_base + ["--task", task, "--seed", str(seed), "--out", str(ep_dir)]
    t0 = time.time()
    with open(log_file, "w") as lf:
        env = os.environ.copy(); env["PYTHONPATH"] = os.path.join(env["FAST_RUA_REPO"], "harness", "src"); proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
    dt = time.time() - t0
    if result_json.is_file():
        try:
            data = json.loads(result_json.read_text())
            return task, seed, f"rc={proc.returncode}({dt:.1f}s)", data
        except Exception:
            return task, seed, f"bad_json({dt:.1f}s)", {"end": "error"}
    return task, seed, f"missing_json_rc={proc.returncode}({dt:.1f}s)", {"end": "error"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", required=True)
    p.add_argument("--api-base", required=True)
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--egl", default="0")
    p.add_argument("--suites", nargs="+", default=SUITES)
    args = p.parse_args()

    work_dir = Path(os.environ["WORK_DIR"])
    harness_py = str(work_dir / "envs/harness/bin/python")
    bench_py = str(work_dir / "envs/bench-libero/bin/python")
    env_file = str(work_dir / "data/libero-pro/env.sh")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd_base = [
        harness_py, "-m", "rua_harness.benches.run",
        "--bench", "libero",
        "--profile", "libero",
        "--python", bench_py,
        "--env-file", env_file,
        "--egl", args.egl,
        "--set", f"api_base={args.api_base}",
        "--set", f"model={args.model_name}",
        "--set", f"sam3_url={args.sam3_url}",
        "--set", "responses=false",
        "--set", "stream=false",
    ]

    jobs = []
    for suite in args.suites:
        for t in range(10):
            for seed in range(40, 50):
                jobs.append((len(jobs) + 1, 0, suite, t, seed, cmd_base, out_dir))
    total = len(jobs)
    jobs = [(i, total, s, t, sd, cb, od) for i, (_, _, s, t, sd, cb, od) in enumerate(jobs, 1)]

    results = []
    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for task, seed, status, data in ex.map(run_one, jobs):
            done_cnt += 1
            results.append((task, seed, data))
            if done_cnt % 20 == 0 or done_cnt == total:
                succ = sum(1 for _, _, d in results if (d.get("verdict") or {}).get("success") is True)
                print(f"[{args.model_name}] progress {done_cnt}/{total}, success={succ}/{done_cnt} ({succ/done_cnt*100:.1f}%)", flush=True)

    summary = {"model": args.model_name, "total": total, "suites": {}}
    latencies = []
    failures = {}
    for suite in args.suites:
        s_res = [d for t, _, d in results if t.startswith(suite + "_t")]
        s_ok = sum(1 for d in s_res if (d.get("verdict") or {}).get("success") is True)
        summary["suites"][suite] = {"total": len(s_res), "success": s_ok, "rate": s_ok / max(1, len(s_res))}
    for _, _, d in results:
        end = d.get("end") or "unknown"
        ok = (d.get("verdict") or {}).get("success") is True
        if not ok:
            reason = (d.get("verdict") or {}).get("failure") or end
            failures[reason] = failures.get(reason, 0) + 1
        for turn in d.get("turns") or []:
            lat = turn.get("latency_s") or turn.get("elapsed_s")
            if isinstance(lat, (int, float)):
                latencies.append(float(lat))

    all_ok = sum(v["success"] for v in summary["suites"].values())
    summary["success"] = all_ok
    summary["rate"] = all_ok / max(1, total)
    summary["failures"] = failures
    if latencies:
        latencies.sort()
        summary["decision_latency_s"] = {
            "count": len(latencies),
            "p50": statistics.median(latencies),
            "p95": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
