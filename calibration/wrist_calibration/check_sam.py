"""对已保存的单腕图像调用本机 SAM3，保留所有返回掩码和深度统计。"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rua_harness.vision.rgbd import DepthScene

from basis import HEIGHT, SAM_URL, WIDTH, digest, require_static, save_json
from observations import profile, read_view


def run(session: Path, out: Path, text: str, point: tuple[int, int]) -> dict[str, Any]:
    """核对文本和固定正点提示，比较各提示首个掩码的帧间一致性。

    Args:
        session: capture.py 保存的物理相机数据。
        out: 新输出目录。
        text: SAM3 英文文本提示。
        point: 静止场景中人工核对的首帧正点，所有帧共同使用。
    """
    require_static()
    u, v = point
    if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
        raise ValueError("正点越界")
    info = profile(session)
    out.mkdir(mode=0o700)
    record: dict[str, Any] = {
        "sam3_url": SAM_URL, "source_session_sha256": digest(session / "session.json"),
        "prompt_text": text, "positive_click_px": point, "coordinates": "wrist_color_optical",
        "reference_mask": None, "base_error_mm": None, "frames": [],
    }
    reference: dict[str, np.ndarray] = {}
    scene = DepthScene(SAM_URL, cams=["wrist"], check_cam=lambda name: name)
    try:
        for frame in info["frames"]:
            frame_id = frame["id"]
            view = read_view(session, info, frame_id, np.eye(4))
            scene.bind(lambda names, current=view: {"wrist": current})
            pos = scene.to_world("wrist", point)
            row: dict[str, Any] = {
                "frame": frame_id, "click_camera_xyz_m": pos.xyz, "warning": pos.warning,
                "click_raw_aligned_depth_m": float(view.depth[v, u]),
                "click_window_depth_m": view.depth_at(point),
            }
            prompts = {"text": {"text": text}, "point": {"points": [point], "labels": [1], "multimask": True}}
            for key, args in prompts.items():
                segments = scene.sam.segment(view.image, **args)
                row[key] = []
                for index, seg in enumerate(segments):
                    mask = seg.mask
                    filename = f"{frame_id}_{key}_{index}.png"
                    Image.fromarray(mask).save(out / filename)
                    if mask.shape != view.depth.shape or not mask.any():
                        raise ValueError("SAM3 掩码尺寸或面积异常")
                    area = int(np.count_nonzero(mask))
                    valid = mask & view.valid()
                    depths = view.depth[valid]
                    entry = {
                        "file": filename, "sha256": digest(out / filename), "area_px": area,
                        "score": float(seg.score), "mask_center_px": seg.center, "box": list(map(int, seg.box)),
                        "includes_click": bool(mask[v, u]), "valid_depth_px": int(depths.size),
                        "valid_depth_pct": 100 * int(depths.size) / area,
                        "median_depth_m": float(np.median(depths)) if depths.size else None,
                    }
                    if index == 0:
                        if key in reference:
                            ref = reference[key]
                            entry["iou_vs_first_top"] = float((ref & mask).sum() / (ref | mask).sum())
                        elif frame == info["frames"][0]:
                            reference[key] = mask
                    row[key].append(entry)
            record["frames"].append(row)
            logging.info("%s 文本 %d，点选 %d，点的相机坐标 %s", frame_id, len(row["text"]),
                         len(row["point"]), row["click_camera_xyz_m"])
    finally:
        scene.close()
    save_json(out / "masks.json", record)
    return record


def main() -> None:
    """在 Spark 本机处理冻结的相机证据，不重新采集。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--point", nargs=2, type=int, required=True)
    args = parser.parse_args()
    run(args.session, args.out, args.text, tuple(args.point))


if __name__ == "__main__":
    main()
