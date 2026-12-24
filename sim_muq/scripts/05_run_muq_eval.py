#!/usr/bin/env python3
"""Run one or more single-wrist-camera MuQ episodes via RuaHarness Episode + MuQSession."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rua_harness.benches.muq import protocol as P
from rua_harness.benches.muq.session import MuQSession
from rua_harness.benches.run import load_config
from rua_harness.runtime.episode import Episode, Settings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pair_1", choices=list(P.TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    default_root = os.environ.get("FAST_RUA_ROOT", ".")
    ap.add_argument("--env-file", default=os.path.join(default_root, "scripts/muq_spark_egl.sh"))
    ap.add_argument("--egl", default="0")
    ap.add_argument("--config", default=os.path.join(default_root, "Fast-RUA/harness/config/benches.yml"))
    args = ap.parse_args()

    work_dir = Path(os.environ.get("WORK_DIR", default_root))
    bench_py = str(work_dir / "envs/bench-muq/bin/python")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    base_cfg = load_config(args.config)
    base_cfg.update({
        "max_turns": 30,
        "budget_s": P.EPISODE_S,
        "ladder": False,
        "api_base": args.api_base,
        "model": args.model,
        "sam3_url": args.sam3_url,
        "responses": False,
        "stream": False,
        "images_max": 12,
        "images_low": 8,
    })
    settings = Settings.from_config(base_cfg)

    results = []
    for seed in args.seeds:
        ep_out = out_root / f"{args.task}_s{seed}"
        ep_out.mkdir(parents=True, exist_ok=True)
        session = MuQSession(
            {"task_name": args.task, "eval_seed": seed},
            python=bench_py,
            env_file=args.env_file,
            egl_device=args.egl,
        )
        ep = Episode(session, settings, ep_out)
        ep.run()
        rj = ep.rec.dir / "result.json"
        data = json.loads(rj.read_text()) if rj.is_file() else {"success": False}
        results.append({"task": args.task, "seed": seed, "verdict": data.get('verdict'), "end": data.get('end'), "turns": data.get("turns")})
        print(f"[{args.model}] {args.task}_s{seed}: end={data.get('end')} verdict={data.get('verdict')}", flush=True)

    (out_root / "batch_summary.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
