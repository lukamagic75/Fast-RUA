"""对同一组实测静态腕图做一次 9B 点选与 SAM3 分割检查，无控制器、无模型工具。"""
from __future__ import annotations

import argparse
import base64
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from rua_harness.vision.rgbd import DepthScene

from basis import HEIGHT, RANDOM_SEED, SAM_URL, WIDTH, digest, require_static, save_json
from observations import profile, read_view

VLM_URL = "http://127.0.0.1:18090"
VLM_MODEL = "Fast-RUA-9B-SFT"
MAX_TOKENS = 80
REQUEST_SECONDS = 90.0
PROMPT = ("Locate the small quadcopter (UAV) in this 640 by 480 wrist photograph. "
          "Return one pixel on the solid center of its fuselage between the rotors. "
          "Use original image pixel coordinates, origin at top left, u right from 0 to 639, "
          "v down from 0 to 479. Answer with a JSON array [u, v] of two integers only. "
          "If the UAV is not visible, return null. No actions or code.")


def decode(text: str) -> tuple[int, int] | None:
    """只接受合法图像范围内的两个 JSON 整数。

    Args:
        text: 模型的纯文本回答，不解析代码或工具请求。
    """
    try:
        point = json.loads(text)
    except json.JSONDecodeError:
        return None
    if type(point) is not list or len(point) != 2 or any(type(i) is not int for i in point):
        return None
    u, v = point
    return (u, v) if 0 <= u < WIDTH and 0 <= v < HEIGHT else None


def _point(client: httpx.Client, image: Path) -> tuple[int, int] | None:
    uri = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": PROMPT}]
    res = client.post("/v1/chat/completions", json={
        "model": VLM_MODEL, "stream": False, "temperature": 0.0, "top_p": 1.0, "seed": RANDOM_SEED,
        "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": content}]})
    res.raise_for_status()
    msg = res.json()["choices"][0]["message"]
    if msg.get("tool_calls") or not isinstance(msg.get("content"), str):
        return None
    return decode(msg["content"])


def run(session: Path, manual: Path, out: Path) -> None:
    """逐帧只推理一次，参考掩码不参与模型输入或候选排序。

    Args:
        session: 冻结的彩色对齐深度会话。
        manual: 同帧人工点提示的 SAM3 记录目录。
        out: 新建的输出目录。
    """
    require_static()
    info = profile(session)
    out.mkdir(mode=0o700)
    key = digest(session / "session.json")
    report: dict[str, Any] = {"serial": info["serial"], "session_sha256": key, "model": VLM_MODEL,
                              "seed": RANDOM_SEED, "prompt": PROMPT, "max_tokens": MAX_TOKENS,
                              "temperature": 0.0, "top_p": 1.0, "motion_authorized": False, "frames": []}
    scene = DepthScene(SAM_URL, cams=["wrist"], check_cam=lambda name: name)
    try:
        with httpx.Client(base_url=VLM_URL, trust_env=False, timeout=REQUEST_SECONDS) as client:
            health = client.get("/").raise_for_status().json()
            if not health["ready"] or health["model"] != VLM_MODEL or health["upstream"] != "http://127.0.0.1:18080/v1/chat/completions":
                raise RuntimeError("9B 后端与预期不一致")
            for f in info["frames"]:
                fid = f["id"]
                view = read_view(session, info, fid, np.eye(4))
                click = _point(client, session / fid / "rgb.png")
                row: dict[str, Any] = {"frame": fid, "click_uv": click, "mask": None}
                report["frames"].append(row)
                if click is not None:
                    u, v = click
                    scene.bind(lambda names, current=view: {"wrist": current})
                    position = scene.to_world("wrist", click)
                    row.update({"click_depth_m": float(view.depth[v, u]), "camera_xyz_m": position.xyz,
                                "depth_warning": position.warning})
                    segments = scene.sam.segment(view.image, points=[click], labels=[1], multimask=True)
                    if segments:
                        seg = segments[0]
                        p = out / f"{fid}_top.png"
                        Image.fromarray(seg.mask).save(p)
                        row.update({"mask": p.name, "sha256": digest(p), "candidates": len(segments),
                                    "score": float(seg.score), "area_px": int(seg.mask.sum()),
                                    "valid_depth_pct": float(100 * (seg.mask & view.valid()).sum() / seg.mask.sum())})
                save_json(out / f"{fid}.json", row)
    finally:
        scene.close()
    baseline = json.loads((manual / "masks.json").read_text())
    if baseline["source_session_sha256"] != key:
        raise ValueError("参考帧来源不同")
    for row in report["frames"]:
        target, = [f for f in baseline["frames"] if f["frame"] == row["frame"]]
        if row["mask"] is not None:
            ref = target["point"][0]
            if digest(manual / ref["file"]) != ref["sha256"]:
                raise ValueError("参考掩码摘要错误")
            a = np.array(Image.open(manual / ref["file"]), dtype=bool)
            b = np.array(Image.open(out / row["mask"]), dtype=bool)
            u, v = row["click_uv"]
            x, y = baseline["positive_click_px"]
            row.update({"iou_vs_manual_prompt": float((a & b).sum() / (a | b).sum()),
                        "inside_manual_mask": bool(a[v, u]), "includes_manual_click": bool(b[y, x])})
        logging.info("%s", row)
    save_json(out / "vlm.json", report)


def main() -> None:
    """运行纯视觉检查。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("session", "manual", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.session, args.manual, args.out)


if __name__ == "__main__":
    main()
