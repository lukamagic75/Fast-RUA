"""Export non-executable route deltas from the checked B controller double."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from offline_support import BLOCKED, KEYS, ROOT, SEALED_SHA, VIEW_SOURCE
from check_fk import Scene, _segment
from test_lite import FAR_START, NEAR_START, FULL, SHORT, LEGACY_EXTRA, DELTAS, Rig, _sealed

LOG = logging.getLogger("route_comparison")


def _summary(rig: Rig) -> dict[str, Any]:
    intervals = [v["settle"] for v in rig.ops]
    return {"MoveJ":sum(k=="MoveJ" for k,n in rig.route), "MoveL":sum(k=="MoveL" for k,n in rig.route),
            "settle_0.5":intervals.count(.5), "settle_0.1":intervals.count(.1),
            "settle_total_s":round(sum(intervals),4),
            "observations":sum(ev[0]=="photo" for ev in rig.events),
            "grips":sum(ev[0]=="grip" for ev in rig.events),
            "lift_checks":sum(ev[0]=="check_lift" for ev in rig.events),
            "releases":sum(ev[0]=="release" for ev in rig.events)}


def export(folder: Path) -> None:
    """Compare the candidate with an authenticated baseline under identical synthetic inputs."""
    if not __debug__:
        raise RuntimeError("Assertions are required")
    folder.mkdir(exist_ok=True,parents=True)
    scene = Scene()
    baseline = _sealed()
    info: dict[str, Any] = dict(conditions={}, sealed_sha256=SEALED_SHA,
                  candidate_sha256=hashlib.sha256((ROOT/"run_rua_p1_p4.py").read_bytes()).hexdigest(),
                  input_kind="MOCK, rounded 19:50 report deltas, no controller",
                  per_task_delta_mm=DELTAS, view_source=VIEW_SOURCE)
    with (folder/"PATH_DIFF.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["起步","原序号","精简序号","指令类型","停靠点","处理","原停稳_s","精简停稳_s",
                    "保留目标及线协议参数相同","等待前到位帧数"])
        for entry, start in (("near",NEAR_START),("via_initial_pose",FAR_START)):
            prefix = [("MoveJ","initial_pose")] if entry=="via_initial_pose" else []
            old = Rig(scene,start=start,runner=baseline).run()
            legacy = Rig(scene,["--legacy-path"],start).run()
            short = Rig(scene,start=start).run()
            assert old.ops==legacy.ops and old.events==legacy.events
            assert old.route==prefix+FULL and short.route==prefix+SHORT
            mapping = []
            index = 0
            for i,op in enumerate(old.ops):
                row = ["经 initial_pose" if prefix else "近起步",i+1]
                if i-len(prefix) in LEGACY_EXTRA:
                    w.writerow([*row,"",op["kind"],op["name"],"删除",op["settle"],"","",""])
                    mapping.append(op["name"])
                    continue
                v = short.ops[index]
                fields = ("kind","name","q","tcp","args")
                assert all(op[field]==v[field] for field in fields)
                assert v["feedback_before_settle"]==2
                index += 1
                w.writerow([*row,index,op["kind"],op["name"],"保留",op["settle"],v["settle"],
                            "是",v["feedback_before_settle"]])
            assert index==len(short.ops) and len(mapping)==6
            info["conditions"][entry]=dict(sealed=_summary(old),compact=_summary(short),
                        legacy=_summary(legacy),legacy_equal=True, retained_equal=index, removed=mapping)
            LOG.info("%s %s",entry,info["conditions"][entry]["compact"])
    extra = []
    for i, label in ((0,"AGV.pos1_shifted -> CurvPlace.pos1"),(2,"Tray.pos1_shifted -> PutTray.pos1")):
        start_idx = short.route.index(("MoveJ",KEYS[i]+".ik_grasp"))+1
        a,b = short.ops[start_idx:start_idx+2]
        assert a["name"]==KEYS[i]+".pos1_shifted" and b["name"]==KEYS[i+1]+".pos1"
        check = _segment(scene,label,a["q"],b["q"])
        extra.append(check)
        LOG.info("%s dip %.5f, tip dip %.5f, start %.5f, end %.5f, pass_joints %s",
                 label,check["dip_mm"],check["tip_proxy_dip_mm"],check["start_mm"][2],check["end_mm"][2],
                 check["pass_joints"])
    info["additional_shifted_segments_mock_only"] = extra
    info["prohibited_io"] = BLOCKED.copy()
    scene.check_unchanged()
    assert not BLOCKED
    (folder/"ROUTE_AUDIT.json").write_text(json.dumps(info,indent=2,ensure_ascii=False,
                                               allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(message)s")
    logging.getLogger("rua").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    export(parser.parse_args().directory)
