"""读取经过摘要和相机模式核验的单腕实测帧。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rua_harness.vision.rgbd import Camera, DepthView

from basis import ALIGNMENT, FPS, HEIGHT, SERIAL, WIDTH, digest, require_static


def profile(session: Path) -> dict[str, Any]:
    """检查颜色内参、已对齐深度和零畸变针孔模型。

    Args:
        session: 采集目录。
    """
    require_static()
    info = json.loads((session / "session.json").read_text())
    if info["serial"] != SERIAL or info["allow_motion"] is not False or info["alignment"] != ALIGNMENT:
        raise ValueError("相机、运动开关或深度对齐模式不匹配")
    for kind in ("color", "depth", "aligned"):
        stream = info[kind]
        if stream["image_size"] != [WIDTH, HEIGHT] or stream["fps"] != FPS:
            raise ValueError("流尺寸或帧率不匹配")
        if stream["format"] != ("format.bgr8" if kind == "color" else "format.z16"):
            raise ValueError("流格式不匹配")
    if info["aligned"]["K"] != info["color"]["K"] or any(info["color"]["coeffs"]):
        raise ValueError("必须使用无畸变的彩色坐标和已对齐的深度")
    k = np.array(info["color"]["K"], dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("内参异常")
    if not 0 < info["depth_scale_m"] < 1 or not info["frames"]:
        raise ValueError("缺帧或深度比例异常")
    return info


def read_view(session: Path, info: dict[str, Any], frame_id: str, transform: np.ndarray) -> DepthView:
    """在指定坐标系中构造原版 harness 的腕相机对象。

    Args:
        session: 采集目录。
        info: 通过 profile 核验的元数据。
        frame_id: 已登记的帧编号。
        transform: 从彩色光学系到所需坐标系的齐次矩阵，单位为米。
    """
    row, = [f for f in info["frames"] if f["id"] == frame_id]
    if Path(frame_id).name != frame_id or not frame_id.startswith("frame_"):
        raise ValueError("无效帧名")
    folder = session / frame_id
    for name in ("rgb.png", "aligned_z16.npy", "raw_z16.npy"):
        if digest(folder / name) != row["sha256"][name]:
            raise ValueError(f"{name} 校验失败")
    depth = np.load(folder / "aligned_z16.npy", allow_pickle=False)
    rgb = np.array(Image.open(folder / "rgb.png").convert("RGB"))
    if depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.uint16 or rgb.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("RGB-D 编码异常")
    camera = Camera.from_cv("wrist", info["color"]["K"], transform, WIDTH, HEIGHT)
    return DepthView("wrist", rgb, depth.astype(np.float32) * info["depth_scale_m"],
                     camera, np.zeros(depth.shape, dtype=bool), frame_id=frame_id)
