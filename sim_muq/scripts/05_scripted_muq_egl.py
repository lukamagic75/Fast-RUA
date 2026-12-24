"""只读提取历史动作常量，逐任务调用现有 MuQSession 做单腕脚本回归。"""
from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image
from rua_harness.benches.muq.session import MuQSession
from rua_harness.runtime.episode import Settings
from rua_harness.runtime.records import Records

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/route_b_20261215/preflight"
CONFIG = {"seed": 1, "tasks": ("pair_1", "pair_2", "pair_3", "pair_4"), "egl": "0"}


def _actions(path: Path) -> list[dict[str, Any]]:
    actions = []
    for line in path.read_text().splitlines():
        tree = ast.parse(json.loads(line)["code"])
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                 and n.func.value.id == "robot" and n.func.attr in ("goto", "gripper", "wait")]
        for call in sorted(calls, key=lambda n: (n.lineno, n.col_offset)):
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            if not kwargs.get("dry_run"):
                actions.append({"op": call.func.attr, "args": [ast.literal_eval(x) for x in call.args],
                                "kwargs": kwargs})
    return actions


def _verify(task: str, out: Path) -> dict[str, Any]:
    path, = (AUDIT / "history/Fast-RUA-9B-SFT").glob(f"{task}_s*/*/cells.jsonl")
    actions = _actions(path)
    assert [a["args"] for a in actions if a["op"] == "gripper"] == [["close"], ["open"]]
    assert actions[-1]["op"] == "wait"
    info = {"task_name": task, "eval_seed": CONFIG["seed"]}
    session = MuQSession(info, python=str(ROOT / "envs/bench-muq/bin/python"),
                         env_file=str(ROOT / "scripts/muq_spark_egl.sh"), egl_device=CONFIG["egl"])
    rec = Records(out / "episodes", info, name=task)
    settings = Settings.from_config({"model": "scripted", "sam3_url": "", "api_base": "http://127.0.0.1:1/v1"})
    try:
        session.open(settings, rec, logging.debug)
        host = session.host
        assert list(host.views()) == ["wrist"]
        ops = {"goto": host._goto, "gripper": host._gripper, "wait": host._wait}
        for action in actions:
            ops[action["op"]](*action["args"], **action["kwargs"])
            action["end_step"] = session.step
        verdict = session.conclude(10.0)
        Image.fromarray(host.pictures()["wrist"]).save(out / f"{task}_final.png")
        row = {"task": task, "seed": CONFIG["seed"], "source": str(path.relative_to(AUDIT)),
               "actions": actions, "verdict": verdict}
        rec.write_json("scripted_result.json", row)
        return row
    finally:
        session.close()
        rec.close()


def main() -> int:
    """运行无 VLM 的四任务仿真回归并校验原八项物理判据。

    Returns:
        四项均通过返回 0，否则返回 1。
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = AUDIT / "scripted"
    out.mkdir(exist_ok=False)
    reports = []
    for task in CONFIG["tasks"]:
        row = _verify(task, out)
        reports.append(row)
        logging.info("%s %s", task, row["verdict"])
        (out / "report.json").write_text(json.dumps(reports, indent=2) + "\n")
    metrics = [r["verdict"]["metrics"] for r in reports]
    return int(not all(m["physical_pass"] and len(m["gates"]) == 8 and all(m["gates"].values()) for m in metrics))


if __name__ == "__main__":
    raise SystemExit(main())
