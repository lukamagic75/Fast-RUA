"""只读核验 Spark 的单腕闭环记录，提取原始判据、末帧与可追溯摘要。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import statistics
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/route_b_20261215"
MATRIX = {"dev": range(1, 6), "repair": range(1, 6), "blind": range(101, 104)}
TASKS = tuple(f"pair_{i}" for i in range(1, 5))
GATES = {"lift","target_xy","target_z","rot","supported_release","stable","penetration","no_warning"}
CONNECTION = {"api_base":"http://127.0.0.1:18090/v1", "sam3_url":"http://127.0.0.1:18300",
              "model":"Fast-RUA-9B-SFT","script":"","max_turns":30,"stream":False,"responses":False,
              "budget_s":1800.0,"images_max":12,"images_low":8}
MASS = ("robot_env","obj_env","hand_obj")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _episode(p: Path, phase: str) -> dict[str, Any]:
    root = p.parent
    result = json.loads(p.read_bytes())
    task, seed = result["task"], result["seed"]
    assert task in TASKS and seed in MATRIX[phase]
    assert root.parent.name == f"{task}_s{seed}" and root.parent.parent.name == task
    assert result["bench"] == "muq" and result["step_limit"] == 800
    assert all(result["settings"].get(k) == v for k,v in CONNECTION.items())
    verdict = result["verdict"]
    metrics = verdict["metrics"]
    gates = metrics["gates"]
    assert set(gates) == GATES and all(isinstance(v,bool) for v in gates.values())
    assert metrics["physical_pass"] == all(gates.values()) == result["success"] == verdict["success"]
    assert verdict["step"] == result["step"] and 0 <= result["step"] <= 800
    with (root / "events.jsonl").open() as events:
        first = json.loads(next(events))
        assert first["kind"] == "sim_open"
        facts = first["facts"]
        observations = [json.loads(line) for line in events if '"kind": "sam3"' in line[:120]]
    assert facts["seed"] == seed and facts["task"] == task
    label = ("eval" if phase == "blind" else "dev") + f"_131_{seed % 100:03d}"
    assert facts["pose_label"] == label and facts["camera_mode"] == "single_wrist_only"
    assert facts["camera_calibration"]["camera_name"] == "wrist_rgb"
    assert all(obs["cam"] == "wrist" for obs in observations)
    system = (root / "prompt.md").read_bytes().split(b"# Task card")[0]
    cells = [json.loads(line) for line in (root/"cells.jsonl").read_text().splitlines()]
    assert len(cells) == result["cells"]
    moves = [x for x in cells if x["step_before"] != x["step_after"]]
    initial = root / "pictures/001_start_wrist.jpg"
    frames = [root / f'frames/cell{x["cell"]:03d}_wrist.jpg' for x in moves]
    final = frames[-1] if frames else initial
    assert (moves[-1]["step_after"] if moves else 0) == result["step"]
    assert all(f.name.endswith("_wrist.jpg") for f in (root/"frames").glob("*.jpg"))
    with Image.open(final) as img:
        assert img.size == (640, 480)
        img.verify()
    pen = metrics["max_penetration_mm"]
    return {"phase":phase, "task":task, "seed":seed, "pose":label,
            "perturbed_body":{"pair_1":"unity_0050","pair_2":"unity_0051"}.get(task,"fixed"),
            "passed":int(metrics["physical_pass"]), "gates":sum(gates.values()),
            "failed_gates":"|".join(k for k,v in gates.items() if not v),
            "step":result["step"], "turns":result["turns"], "end":result["end"],
            "lift_mm":metrics["lift_mm"], "xy_mm":metrics["target_xy_mm"],
            "z_mm":metrics["target_z_mm"], "rot_rad":metrics["rot_err_rad"],
            **{k+"_mm":pen[k] for k in MASS}, "solver_warnings":metrics["solver_warnings"],
            "nonhand_contact":int(metrics["nonhand_robot_contact"]), "seconds":result["seconds"],
            "sam3_calls":len(observations), "gateway_lost_s":result["gateway_lost_s"],
            "errors":len(result["errors"]), "cell_errors":sum(bool(x.get("error")) for x in cells),
            "start_sha256":_sha(initial), "system_sha256":hashlib.sha256(system).hexdigest(),
            "frame":str(final.relative_to(BASE)), "frame_sha256":_sha(final),
            "result":str(p.relative_to(BASE)), "result_sha256":_sha(p)}


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = [r for r in rows if r["passed"]]
    stats = {"n":len(rows), "pass":len(passed), "pct":round(100 * len(passed)/len(rows),3),
             "unique_start_jpg":len({r["start_sha256"] for r in rows}),
             "failed":[r["seed"] for r in rows if not r["passed"]],
             "invalid":[r["seed"] for r in rows if r["errors"] or r["end"]=="error"],
             "warnings":sum(r["solver_warnings"] for r in rows),
             "nonhand_contacts":sum(r["nonhand_contact"] for r in rows),
             "sam3_calls":sum(r["sam3_calls"] for r in rows),
             "total_s":round(sum(r["seconds"] for r in rows),1)}
    for key in ("xy_mm","rot_rad","robot_env_mm","obj_env_mm","hand_obj_mm"):
        vals = [r[key] for r in rows]
        stats[key] = {"mean":round(statistics.fmean(vals),7),"max":max(vals),"min":min(vals),
                      "median":statistics.median(vals),
                      "pass_mean":round(statistics.fmean(r[key] for r in passed),7) if passed else None}
    return stats


def main() -> None:
    """核对原始证据，一次性盲测只允许整批退出后汇总。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=MATRIX)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    src = BASE / args.phase
    tasks = ("pair_3",) if args.phase == "repair" else TASKS
    if args.phase == "blind" or not args.progress:
        assert (src/"exit_code").read_text().strip()=="0"
    paths = sorted(src.glob("pair_*/pair_*_s*/pair_*-*/result.json"))
    rows = [_episode(path,args.phase) for path in paths]
    ids = {(r["task"],r["seed"]) for r in rows}
    assert len(ids)==len(rows) and len({r["system_sha256"] for r in rows}) <= 1
    if args.progress:
        for r in rows:
            logging.info("%(task)s s%(seed)s  %(gates)s/8  %(step)s steps  xy=%(xy_mm)s  rot=%(rot_rad)s  r=%(robot_env_mm)s  %(end)s  %(failed_gates)s",r)
        return
    assert ids == {(task,seed) for task in tasks for seed in MATRIX[args.phase]}
    assert len(list(src.glob("pair_*/pair_*_s*/pair_*-*"))) == len(ids)
    for task in tasks:
        batch = json.loads((src/task/"batch_summary.json").read_text())
        assert [x["seed"] for x in batch] == list(MATRIX[args.phase])
        for x in batch:
            row = next(r for r in rows if r["task"]==task and r["seed"]==x["seed"])
            assert x["task"]==task and x["verdict"]["metrics"]["physical_pass"] == bool(row["passed"])
    report = {t:_summary([r for r in rows if r["task"]==t]) for t in tasks}
    report["all"] = _summary(rows)
    history = src/"episodes.csv"
    with history.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (src/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (src/"evidence.sha256").write_text("".join(f"{r[k+'_sha256']}  {r[k]}\n" for r in rows for k in ("result","frame")))
    for t,s in report.items():
        logging.info("%s %s/%s mean XY %.4f, mean rot %.5f, max penetration %s, failed seeds %s, start hashes %s, infrastructure errors %s",
                     t,s["pass"],s["n"],s["xy_mm"]["mean"],s["rot_rad"]["mean"],
                     [s[k+"_mm"]["max"] for k in MASS],s["failed"],s["unique_start_jpg"],s["invalid"])


if __name__ == "__main__":
    main()
