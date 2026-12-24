"""冻结选点后只读评分，不发送推理请求。"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.episode import TOOLS
from rua_harness.vision import overlay
from rua_harness.vision.rgbd import WINDOW, spot

from basis import digest, require_static, save_json
from observations import profile, read_view

BASE = Path(__file__).resolve().parent
LIVE = BASE.parent / "live"
REF = BASE.parent / "sam"
CONFIG = json.loads((BASE / "protocol.json").read_text())
COUNTERS = ["00539", "00540", "00541"]


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _validate_wire(trial: dict[str, Any], counter: str, rendered: bytes) -> dict[str, Any]:
    folder = Path("runs/serve/gw_9b") / counter
    request, reply = folder / "request.json", folder / "response.json"
    req = _read(request)
    ans = _read(reply)
    assert req["model"] == CONFIG["model"] and req["tools"] == TOOLS and req["tool_choice"] == "auto"
    assert req["temperature"] == 0 and req["top_p"] == 1 and "response_format" not in req
    assert [m["role"] for m in req["messages"]] == ["system", "user"]
    assert req["messages"][0]["content"] == system_prompt("muq")
    content = req["messages"][1]["content"]
    texts = " ".join(x["text"] for x in content if x["type"] == "text")
    assert CONFIG["instruction"] in texts and "365,235" not in texts and "365, 235" not in texts
    img, = [x["image_url"]["url"] for x in content if x["type"] == "image_url"]
    assert base64.b64decode(img.split(",",1)[1],validate=True) == rendered
    assert trial["grid_sha256"] == hashlib.sha256(rendered).hexdigest()
    result, = ans["choices"]
    tool, = result["message"]["tool_calls"]
    assert tool["function"]["name"] == "python" and result["finish_reason"]=="tool_calls"
    code = json.loads(tool["function"]["arguments"])["code"]
    evidence = BASE / trial["harness_dir"]
    assert code.strip() == (evidence/"cells/001.py").read_text().strip()
    sample = _read(evidence/"result.json")
    assert not sample["errors"] and sample["turns"] == sample["cells"] == 1
    assert trial["tool_calls"] == {"find": 1} and not trial["refused"]
    events = [json.loads(s) for s in (evidence/"events.jsonl").read_text().splitlines()]
    vlm, = [e for e in events if e["kind"]=="request"]
    sam, = [e for e in events if e["kind"]=="sam3"]
    assert vlm["status"] == 200 and vlm["attempt"] == 1
    assert sam["prompt"] == {"points": [trial["obs"]["uv"]], "labels": [1]}
    assert sam["found"] == trial["obs"]["raw_count"] and not trial["obs"]["forwarded"]
    return {"gateway_id":counter,"request_sha256":digest(request),"response_sha256":digest(reply),
            "tool":"python","code":code.strip(),"temperature_top_p":[req["temperature"],req["top_p"]],
            "sam_prompt":sam["prompt"],"sam_candidates":sam["found"]}


def _mask(path: Path, expected: str) -> np.ndarray:
    assert digest(path) == expected
    mask = np.asarray(Image.open(path),dtype=bool)
    assert mask.shape == (480,640)
    return mask


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def main() -> None:
    """将同帧人工点提示掩码只用作离线参照，独立复核三次工具调用与深度窗口。"""
    require_static()
    if (BASE / "exit_code").read_text().strip() != "0":
        raise RuntimeError("Not a finished run.")
    for name, expected in _read(BASE/"prediction_lock.json").items():
        if digest(BASE/name) != expected:
            raise ValueError(f"Unsealed file {name}")
    meta = profile(LIVE)
    trials = _read(BASE / "predictions.json")
    assert [t["frame"] for t in trials] == CONFIG["frames"]
    if not all(t["obs"] and t["obs"]["method"] == "find" for t in trials):
        raise ValueError("Tool format failure: inspect receipts without rerunning.")
    reference = _read(REF / "masks.json")
    assert reference["source_session_sha256"] == digest(LIVE/"session.json")
    report, masks, wires = [], [], []
    for trial, counter, src, ref in zip(trials, COUNTERS, meta["frames"], reference["frames"], strict=True):
        name, obs = trial["frame"], trial["obs"]
        assert name == src["id"] == ref["frame"]
        assert trial["rgb_sha256"] == src["sha256"]["rgb.png"] and trial["aligned_sha256"] == src["sha256"]["aligned_z16.npy"]
        view = read_view(LIVE, meta, name, np.eye(4))
        grid, _ = overlay.render(view.image, cam="wrist", grid=True)
        wires.append(_validate_wire(trial, counter, overlay.jpeg(grid, CONFIG["jpeg_quality"])))
        baseline = ref["point"][0]
        m = _mask(BASE/"prediction"/name/obs["mask_file"], obs["mask_sha256"])
        other = _mask(REF/baseline["file"], baseline["sha256"])
        u,v = obs["uv"]
        iou = _iou(m, other)
        assert 0 <= u < 640 and 0 <= v < 480 and obs["includes_click"] == bool(m[v,u])
        match = bool(m[v,u] and other[v,u] and iou >= CONFIG["score_rule"]["min_iou"])
        fixed = np.load(LIVE/name/"aligned_z16.npy", allow_pickle=False)
        radius = WINDOW//2
        patch = fixed[max(v-radius,0):v+radius+1, max(u-radius,0):u+radius+1]
        xyz = spot({"wrist":view}, "wrist", (u,v)).xyz
        assert (list(xyz) if xyz is not None else None) == obs["camera_xyz_m"]
        if xyz is not None:
            k = np.array(meta["color"]["K"])
            expected = np.linalg.solve(k,np.array([u,v,1.0])) * obs["window_depth_m"]
            assert np.max(np.abs(expected-xyz)) <= 0.0000501
        row = {"frame":name,"u":u,"v":v,"hit_2d":int(match),"sam_score":obs["score"],
               "area_px":int(m.sum()),"inside_reference":int(other[v,u]),"inside_prediction":int(m[v,u]),
               "intersection_px":int((m & other).sum()),"union_px":int((m | other).sum()),
               "iou_same_frame_manual_prompt":iou,"iou_automatic_vs_first":_iou(m,masks[0]) if masks else None,
               "raw_aligned_z16_center":int(fixed[v,u]), "window_nonzero":int(np.count_nonzero(patch)),
               "window_total":int(patch.size),"window_depth_m":obs["window_depth_m"],
               "mask_valid_depth_pct":float(100*(view.valid() & m).sum()/m.sum()),
               "xyz_x_m":xyz[0] if xyz else None,"xyz_y_m":xyz[1] if xyz else None,
               "xyz_z_m":xyz[2] if xyz else None,"reason":"ok" if xyz else "no_depth_in_5x5",
               "automatic_mask_sha256":obs["mask_sha256"],"manual_prompt_mask_sha256":baseline["sha256"]}
        report.append(row)
        masks.append(m)
        logging.info("%s %s", name, {k:v for k,v in row.items() if "sha256" not in k})
    summary = {"observations":3, "native_find":len(wires), "hit_2d":sum(x["hit_2d"] for x in report),
               "valid_xyz":sum(x["xyz_z_m"] is not None for x in report),
               "mean_iou":float(np.mean([x["iou_same_frame_manual_prompt"] for x in report])),
               "mean_score":float(np.mean([x["sam_score"] for x in report])),
               "reference":"same-frame SAM3 top mask from B-03-P; not pixel GT",
               "prediction_lock_sha256":digest(BASE/"prediction_lock.json"),
               "world_frame":"D435i color optical; not robot base","motion":False}
    save_json(BASE/"wire_audit.json",wires)
    save_json(BASE/"scores.json",{"summary":summary,"frames":report})
    with (BASE/"scores.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    logging.info("%s",summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(message)s")
    main()
