"""FR3C 单腕只读检查共用的约定。没有机械臂、手爪或运动接口。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

SERIAL = os.environ.get("D435I_SERIAL", "<D435I_SERIAL>")
WIDTH, HEIGHT, FPS = 640, 480, 30
WARMUP, SAMPLES, TIMEOUT_MS = 30, 3, 6000
SAM_URL = "http://127.0.0.1:18300"
ALIGNMENT = "align_depth_to_color"
RANDOM_SEED = 42
MAX_TRANSLATION_MM, MAX_ROTATION_DEG, MAX_WORLD_MM = 3.0, 2.0, 5.0


def require_static() -> None:
    """拒绝缺失或非零的运动开关。

    Raises:
        PermissionError: 环境没有显式关闭运动。
    """
    if os.environ.get("ALLOW_MOTION") != "0":
        raise PermissionError("必须显式设置 ALLOW_MOTION=0")


def digest(path: Path) -> str:
    """返回文件的 SHA-256。

    Args:
        path: 输入文件。
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, obj: Any) -> None:
    """只新建 JSON，拒绝覆盖任何已有观测。

    Args:
        path: 新的输出路径。
        obj: 不含非有限数值的记录。
    """
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf8") as out:
        out.write(data)
