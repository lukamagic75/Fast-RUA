"""只读取已导出的配对观测，估计 T_flange_cam 并按独立实测参照复核。不写设备或运行配置。"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rua_harness.vision.rgbd import spot

from basis import (MAX_ROTATION_DEG, MAX_TRANSLATION_MM, MAX_WORLD_MM,
                   SERIAL, digest, require_static, save_json)
from observations import profile, read_view

RIGID_ATOL = 1e-6
MIN_FIT = 3


def rigid(matrix: Any) -> np.ndarray:
    """验证列向量约定下的刚体变换。

    Args:
        matrix: 长度以米表示的 4×4 刚体矩阵。
    """
    x = np.asarray(matrix, dtype=float)
    if x.shape != (4, 4) or not np.all(np.isfinite(x)):
        raise ValueError("需要有限 4×4 齐次矩阵")
    r = x[:3, :3]
    if (not np.allclose(x[3], [0, 0, 0, 1], atol=RIGID_ATOL, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=RIGID_ATOL, rtol=0)
            or abs(np.linalg.det(r) - 1.0) > RIGID_ATOL):
        raise ValueError("非刚体矩阵或反射矩阵")
    return x


def _vector(value: Any) -> np.ndarray:
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("缺少有限的实测 XYZ")
    return p


def fit(pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """用固定板和多姿态配对数据求眼在手上的外参。

    Args:
        pairs: 仅拟合组的 (T_base_flange, T_cam_board)。
    """
    if len(pairs) < MIN_FIT:
        raise ValueError("少于三组拟合姿态")
    flange, board = zip(*[(rigid(f), rigid(b)) for f, b in pairs])
    for poses in (flange, board):
        axes = [cv2.Rodrigues(p[:3, :3] @ poses[0][:3, :3].T)[0].ravel() for p in poses[1:]]
        if np.linalg.matrix_rank(np.array(axes), tol=RIGID_ATOL) < 2:
            raise ValueError("姿态旋转轴退化，无法估计手眼外参")
    r, t = cv2.calibrateHandEye([x[:3, :3] for x in flange], [x[:3, 3] for x in flange],
                                [y[:3, :3] for y in board], [y[:3, 3] for y in board],
                                method=cv2.CALIB_HAND_EYE_PARK)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = r, t.reshape(3)
    return rigid(result)


def error(actual: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """求两刚体变换的平移模长差与相对旋转角。

    Args:
        actual: 估计值。
        reference: 同一坐标约定下的参考值。
    """
    delta = np.linalg.inv(rigid(reference)) @ rigid(actual)
    cosine = np.clip((np.trace(delta[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(1000 * np.linalg.norm(delta[:3, 3])), float(np.rad2deg(np.arccos(cosine)))


def within(measured: float, limit: float) -> bool:
    """严格小于判据，避免数值舍入将边界判成合格。

    Args:
        measured: 未经显示舍入的误差。
        limit: 同单位的严格上限。
    """
    return bool(0 <= measured < limit and not np.isclose(measured, limit, rtol=0, atol=1e-10))


def _check_split(records: list[dict[str, Any]]) -> None:
    ids = [r["id"] for r in records]
    if not all(isinstance(s, str) and s.strip() for s in ids) or len(ids) != len(set(ids)):
        raise ValueError("观测编号为空或重复")
    if {r["split"] for r in records} != {"fit", "check"}:
        raise ValueError("拟合和留出实测数据必须同时存在")
    seen = []
    for r in records:
        p = rigid(r["T_base_flange"])
        if any(np.allclose(p, q, atol=RIGID_ATOL, rtol=0) for q in seen):
            raise ValueError("重复的法兰姿态，不能当独立观测")
        seen.append(p)


def _world_checks(item: dict[str, Any], root: Path, camera: dict[str, Any],
                  estimate: np.ndarray) -> list[dict[str, Any]]:
    session = root / item["session"]
    if digest(session / "session.json") != item["session_sha256"]:
        raise ValueError("RGB-D 会话摘要不一致")
    meta = profile(session)
    if meta["color"]["K"] != camera["K"] or meta["depth_scale_m"] != camera["depth_scale_m"]:
        raise ValueError("实测帧的内参或深度比例与共用配置不符")
    transform = rigid(item["T_base_flange"]) @ estimate
    view = read_view(session, meta, item["frame_id"], transform)
    rows = []
    for pt in item.get("points", []):
        u, v = pt["pixel_uv"]
        if (type(u) is not int or type(v) is not int or not 0 <= v < view.depth.shape[0]
                or not 0 <= u < view.depth.shape[1] or not view.valid()[v, u]):
            raise ValueError("核验点没有有效的对齐深度")
        xyz = spot({"wrist": view}, "wrist", (u, v))
        if xyz.xyz is None or xyz.warning:
            raise ValueError("to_world 无有效值")
        measured = _vector(pt["independent_base_xyz_m"])
        distance = float(np.linalg.norm(np.asarray(xyz.xyz) - measured) * 1000.0)
        rows.append({"uv": [u, v], "predicted_base_xyz_m": list(xyz.xyz),
                     "reference_base_xyz_m": measured.tolist(), "error_mm": distance})
    return rows


def evaluate(path: Path, config: Path) -> dict[str, Any]:
    """对拟合和留出观测分别计算，始终将运动授权维持为关闭。

    Args:
        path: 使用实测坐标和独立参考的输入 JSON。
        config: 已实测内参的共享无运动配置。
    """
    require_static()
    req = json.loads(path.read_text())
    cfg = json.loads(config.read_text())
    if (cfg.get("ALLOW_MOTION") != 0 or cfg.get("allow_motion") is not False
            or cfg.get("motion_authorized") is not False or cfg.get("control_rpc") is not None):
        raise PermissionError("拒绝运动配置")
    camera, = cfg["cameras"]
    if (req["serial"] != SERIAL or camera["serial"] != SERIAL or req["length_unit"] != "m"
            or camera["transform_name"] != "T_flange_cam" or camera["role"] != "wrist"):
        raise ValueError("相机、坐标系或长度单位错误")
    if not req.get("independent_reference_source") or req.get("data_kind") not in ("field", "synthetic"):
        raise ValueError("请提供独立测量来源并区分实测、合成")
    records = req["observations"]
    _check_split(records)
    base_board = rigid(req["independent_T_base_board"])
    ids = [r["id"] for r in records if r["split"] == "fit"]
    estimate = fit([(rigid(r["T_base_flange"]), rigid(r["T_cam_board"]))
                    for r in records if r["split"] == "fit"])
    checked = []
    for row in records:
        if row["split"] != "check":
            continue
        flange, board = rigid(row["T_base_flange"]), rigid(row["T_cam_board"])
        reference = np.linalg.inv(flange) @ base_board @ np.linalg.inv(board)
        dist, angle = error(estimate, reference)
        closure, _ = error(flange @ estimate @ board, base_board)
        checks = _world_checks(row, path.parent, camera, estimate) if row.get("points") else []
        checked.append({"id": row["id"], "hand_eye_mm": dist, "hand_eye_deg": angle,
                        "board_closure_mm": closure, "world_points": checks})
    mm, deg = (max(x[k] for x in checked) for k in ("hand_eye_mm", "hand_eye_deg"))
    xyz = [p["error_mm"] for row in checked for p in row["world_points"]]
    world = max(xyz) if xyz else None
    hand_ok = within(mm, MAX_TRANSLATION_MM) and within(deg, MAX_ROTATION_DEG)
    world_ok = within(world, MAX_WORLD_MM) if world is not None else None
    return {"data_kind": req["data_kind"], "serial": SERIAL, "fit_ids": ids, "check": checked,
            "input_sha256": digest(path), "config_sha256": digest(config),
            "candidate_T_flange_cam": estimate.tolist(), "max_translation_mm": mm,
            "max_rotation_deg": deg, "max_to_world_mm": world, "hand_eye_within_limits": hand_ok,
            "to_world_within_limit": world_ok, "motion_authorized": False,
            "status": "offline_estimate_only"}


def main() -> None:
    """生成单独报告，禁止据此自动启动运动。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("observations", "config", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = evaluate(args.observations, args.config)
    save_json(args.out, result)
    logging.warning("离线估计完成，运动授权始终关闭。报告 %s", args.out)


if __name__ == "__main__":
    main()
