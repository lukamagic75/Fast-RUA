"""从 D435i 实测流生成两项目共用的无运动配置及相机系数值核对。"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyrealsense2 as rs
from rua_harness.benches.muq.protocol import CAMERA_CONFIGS
from rua_harness.vision.rgbd import spot

from basis import (ALIGNMENT, HEIGHT, MAX_ROTATION_DEG, MAX_TRANSLATION_MM, MAX_WORLD_MM,
                   SERIAL, WIDTH, digest, require_static, save_json)
from observations import profile, read_view

GRID_PX = 32
INTRINSICS_TOL_PX = 1e-6


def _intrinsics(color: dict[str, Any]) -> Any:
    obj = rs.intrinsics()
    obj.width, obj.height = color["image_size"]
    k = color["K"]
    obj.fx, obj.fy = k[0][0], k[1][1]
    obj.ppx, obj.ppy = k[0][2], k[1][2]
    obj.model = getattr(rs.distortion, color["model"].split(".")[-1])
    obj.coeffs = color["coeffs"]
    return obj


def check_optical(session: Path, info: dict[str, Any]) -> dict[str, Any]:
    """比较 SDK 与 to_world 共用的 spot 在相机系、相同深度下的计算结果。

    Args:
        session: 实测数据目录。
        info: 采集元数据。
    """
    intr = _intrinsics(info["color"])
    ref = CAMERA_CONFIGS["real_d435i"]
    reference = [ref[key] for key in ("fx", "fy", "cx", "cy")]
    current = np.array([intr.fx, intr.fy, intr.ppx, intr.ppy])
    diff = float(np.max(np.abs(current - reference)))
    if diff > INTRINSICS_TOL_PX or (ref["width"], ref["height"]) != (WIDTH, HEIGHT):
        raise ValueError("实测内参与 real_d435i 不一致，请核查相机模式")
    per_frame = []
    all_errors = []
    for frame in info["frames"]:
        view = read_view(session, info, frame["id"], np.eye(4))
        valid = view.valid()
        errors = []
        rgb, raw = frame["color"], frame["raw_depth"]
        if rgb["domain"] != raw["domain"]:
            raise ValueError("RGB 与深度时间戳不在同一时钟域")
        for v in range(GRID_PX // 2, HEIGHT, GRID_PX):
            for u in range(GRID_PX // 2, WIDTH, GRID_PX):
                if not valid[v, u]:
                    continue
                d = view.depth_at((u, v))
                pos = spot({"wrist": view}, "wrist", (u, v))
                if d is None or pos.xyz is None or pos.warning:
                    raise ValueError("有效像素反投影失败")
                ref_xyz = rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], d)
                errors.append(float(np.linalg.norm(np.array(pos.xyz) - ref_xyz) * 1000.0))
        if not errors:
            raise ValueError("无有效深度")
        per_frame.append({"frame": frame["id"], "valid_grid_points": len(errors),
                          "rgb_depth_delta_ms": abs(rgb["timestamp_ms"] - raw["timestamp_ms"]),
                          "max_optical_difference_mm": max(errors), "valid_nonzero": frame["nonzero"],
                          "nonzero_pct": frame["nonzero"] * 100.0 / frame["total"]})
        all_errors.extend(errors)
    return {"frame": "wrist_color_optical", "independent_base_reference": False,
            "intrinsics_max_delta_px": diff, "grid_step_px": GRID_PX, "frames": per_frame,
            "count": len(all_errors), "max_optical_difference_mm": max(all_errors),
            "mean_optical_difference_mm": float(np.mean(all_errors)), "base_error_mm": None}


def build_config(info: dict[str, Any], source_sha: str) -> dict[str, Any]:
    """仅录入已核验的内参，手眼外参、桌高和软限位不得用示例值。

    Args:
        info: 实测流参数。
        source_sha: session.json 文件摘要。
    """
    return {
        "schema": "fr3c_d435i_offline_v1", "consumers": ["Fast-RUA", "pi0.5"],
        "arm": "FR3C", "hand": "DexHand021 S", "ALLOW_MOTION": 0, "allow_motion": False,
        "motion_authorized": False, "mode": "observation_only", "control_rpc": None,
        "cameras": [{"role": "wrist", "camera_name": "wrist_rgb", "model": "RealSense D435i",
                     "serial": SERIAL, "firmware": info["firmware"], "aligned_depth": ALIGNMENT,
                     "image_size": info["color"]["image_size"], "fps": info["color"]["fps"],
                     "color_format": "BGR8", "depth_format": "Z16", "K": info["color"]["K"],
                     "distortion": info["color"]["model"], "coeffs": info["color"]["coeffs"],
                     "depth_scale_m": info["depth_scale_m"], "translation_units": "meters",
                     "transform_name": "T_flange_cam", "transform": None}],
        "transform_convention": "p_base = T_base_flange @ T_flange_cam @ p_color_optical",
        "table_guard": {"table_z_m": None, "clearance_m": None, "tool_radius_m": None},
        "safety_soft_limits": None, "motion_speed_m_s": None,
        "calibration_review": {"status": "intrinsics_only", "source_session_sha256": source_sha,
                               "hand_eye_translation_mm": None, "hand_eye_rotation_deg": None,
                               "to_world_base_error_mm": None,
                               "required_strict_less_than": {"hand_eye_mm": MAX_TRANSLATION_MM,
                                                             "hand_eye_deg": MAX_ROTATION_DEG,
                                                             "to_world_mm": MAX_WORLD_MM}},
    }


def main() -> None:
    """核验同一批实测帧，禁止直接覆写已存在的配置。"""
    require_static()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("session", "report", "config"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.config.exists() or args.report.exists():
        raise FileExistsError("配置或报告已存在")
    info = profile(args.session)
    report = check_optical(args.session, info)
    cfg = build_config(info, digest(args.session / "session.json"))
    save_json(args.report, report)
    save_json(args.config, cfg)
    logging.info("数值检查 %s, 实测基座误差仍待填写", report)


if __name__ == "__main__":
    main()
