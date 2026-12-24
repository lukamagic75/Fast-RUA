#!/usr/bin/env python3
"""GPU EGL end-to-end self-test of single-wrist-camera MuQ adapter via MuQSession/Server/Host."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from rua_harness.benches.muq import protocol as P
from rua_harness.benches.muq.session import MuQSession
from rua_harness.benches.pose import rotation_of
from rua_harness.motion.driver import EpisodeOver
from rua_harness.runtime.episode import Settings
from rua_harness.runtime.records import Records


def save_png(arr: np.ndarray, path: Path, mark_xy: tuple[float, float] | None = None) -> None:
    img = arr.copy()
    if mark_xy is not None:
        x, y = int(round(mark_xy[0])), int(round(mark_xy[1]))
        cv2.drawMarker(img, (x, y), (255, 40, 40), markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)
    Image.fromarray(img).save(path)


def make_pose(xyz, pitch=90.0, yaw=-90.0, roll=0.0) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = rotation_of(pitch, yaw, roll)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def main() -> int:
    work_dir = Path(os.environ.get("WORK_DIR", os.environ.get("FAST_RUA_ROOT", ".")))
    bench_py = str(work_dir / "envs/bench-muq/bin/python")
    gpu_env = str(work_dir / "scripts/muq_spark_egl.sh")
    out_dir = work_dir / "runs/stage3_selftest"
    kf_dir = out_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    rec = Records(out_dir / "episodes", {"task_name": "pair_1", "eval_seed": 1})
    settings = Settings.from_config({"api_base": "http://127.0.0.1:1/v1", "model": "selftest", "sam3_url": ""})
    session = MuQSession({"task_name": "pair_1", "eval_seed": 1}, python=bench_py, env_file=gpu_env, egl_device="0")

    t0 = time.time()
    session.open(settings, rec, lambda *a, **kw: None)
    host = session.host
    report: dict = {"task": "pair_1", "seed": 1, "open_s": round(time.time() - t0, 2)}

    try:
        # ---- Test A: Overview wrist look + 3D back-projection accuracy ----
        gt0 = session.call("gt_poses")
        uav_xyz = np.asarray(gt0["object_xyz"], dtype=float)
        views = host.views()
        assert list(views.keys()) == ["wrist"], f"Expected single wrist cam, got {list(views.keys())}"
        v_wrist = views["wrist"]
        px_uav = host._to_pixel(uav_xyz, "wrist")
        assert px_uav is not None, f"UAV {uav_xyz} is not visible in overview wrist camera!"
        spot = host._to_world("wrist", px_uav)
        proj_xyz = np.asarray(spot.xyz, dtype=float)

        cam_pose = v_wrist.camera.pose
        ray_dir = proj_xyz - cam_pose[:3, 3]
        ray_gt = session.call("ray_surface", cam_pos=cam_pose[:3, 3].tolist(), ray_dir=ray_dir.tolist())
        hit_xyz = np.asarray(ray_gt["hit_xyz"], dtype=float)
        surface_err_mm = float(np.linalg.norm(proj_xyz - hit_xyz) * 1000.0)
        reproj_px = host._to_pixel(proj_xyz, "wrist")
        reproj_px_err = float(np.hypot(reproj_px[0] - px_uav[0], reproj_px[1] - px_uav[1]))
        save_png(v_wrist.image, kf_dir / "01_overview.png", mark_xy=px_uav)

        report["test_a_backprojection"] = {
            "uav_gt_xyz": np.round(uav_xyz, 5).tolist(),
            "pixel_xy": list(px_uav),
            "backprojected_xyz": np.round(proj_xyz, 5).tolist(),
            "ray_surface_gt_xyz": np.round(hit_xyz, 5).tolist(),
            "surface_3d_error_mm": round(surface_err_mm, 3),
            "reproj_pixel_err_px": round(reproj_px_err, 3),
            "depth_at_pixel_m": round(float(v_wrist.depth[int(round(px_uav[1])), int(round(px_uav[0]))]), 4),
            "source": spot.source,
        }
        print("TEST_A_BACKPROJ:", json.dumps(report["test_a_backprojection"]), flush=True)

        # ---- Test B: FR3C 6-DoF IK accuracy across 6 representative poses ----
        pregrasp_xyz = np.array([0.2963, 0.0299, 0.4286], dtype=float)
        grasp_xyz = uav_xyz + np.array([0.0, 0.0, -0.0147])
        lift_xyz = grasp_xyz + np.array([-0.1166, -0.0285, 0.040])
        transit_xyz = np.array([0.150, 0.300, 0.340], dtype=float)
        tgt_uav = np.array(P.TASKS["pair_1"]["target_xyz_m"], dtype=float)
        place_above_xyz = tgt_uav + np.array([0.0, 0.0, 0.100])
        place_xyz = tgt_uav + np.array([0.0, 0.0, -0.011])
        curving_view_xyz = np.array([0.2108, 0.2582, 0.3178], dtype=float)

        ik_poses = [
            ("overview", host.start_tcp),
            ("pregrasp", make_pose(pregrasp_xyz, 71.7, 26.3, 114.2)),
            ("grasp", make_pose(grasp_xyz, 90.0, -90.0, 0.0)),
            ("lift", make_pose(lift_xyz, 90.0, -90.0, 0.0)),
            ("place_above", make_pose(place_above_xyz, 90.0, 0.0, 0.0)),
            ("place", make_pose(place_xyz, 90.0, 0.0, 0.0)),
        ]
        ik_results = []
        for pname, T in ik_poses:
            r = session.call("reach", pose=T)["reach"]
            ik_results.append({
                "name": pname,
                "ok": bool(r["ok"]),
                "err_mm": round(float(r["err_m"]) * 1000.0, 4),
                "err_deg": round(float(r["err_deg"]), 4),
            })
        report["test_b_ik"] = {
            "success_count": sum(1 for x in ik_results if x["ok"]),
            "total": len(ik_results),
            "max_pos_err_mm": max(x["err_mm"] for x in ik_results),
            "max_rot_err_deg": max(x["err_deg"] for x in ik_results),
            "cases": ik_results,
        }
        print("TEST_B_IK:", json.dumps(report["test_b_ik"]), flush=True)

        # ---- Test C: Scripted Pair 1 Pick-and-Place via Host API ----
        m_pre = host._goto(pregrasp_xyz, pitch=71.7, yaw=26.3, roll=114.2, grip="open", speed=0.22)
        save_png(host._image("wrist"), kf_dir / "02_pregrasp.png")

        m_desc = host._goto(grasp_xyz, pitch=90.0, yaw=-90.0, roll=0.0, speed=0.14)
        g_close = host._gripper("close")
        save_png(host._image("wrist"), kf_dir / "03_grasp_contact.png")

        m_lift = host._goto(lift_xyz, pitch=90.0, yaw=-90.0, roll=0.0, speed=0.15)
        save_png(host._image("wrist"), kf_dir / "04_lift_hold.png")

        m_transit = host._goto(transit_xyz, pitch=90.0, yaw=0.0, roll=0.0, speed=0.20)
        m_above = host._goto(place_above_xyz, pitch=90.0, yaw=0.0, roll=0.0, speed=0.20)
        m_place = host._goto(place_xyz, pitch=90.0, yaw=0.0, roll=0.0, speed=0.10)
        g_open = host._gripper("open")
        m_retreat = host._goto(place_above_xyz, pitch=90.0, yaw=0.0, roll=0.0, speed=0.18)
        m_view = host._goto(curving_view_xyz, pitch=67.1, yaw=69.1, roll=99.7, speed=0.22)
        try:
            host._wait(20)
        except EpisodeOver:
            pass
        save_png(host._image("wrist"), kf_dir / "05_place_settled.png")

        verdict = session.conclude(10.0)
        report["test_c_pick_place"] = {
            "pregrasp_reached": m_pre.reached,
            "descend_reached": m_desc.reached,
            "grip_holding": g_close.holding,
            "grip_width_m": round(g_close.width_m, 4),
            "lift_reached": m_lift.reached,
            "transit_reached": m_transit.reached,
            "place_above_reached": m_above.reached,
            "place_reached": m_place.reached,
            "release_holding": g_open.holding,
            "retreat_reached": m_retreat.reached,
            "curving_view_reached": m_view.reached,
            "verdict": verdict,
        }
        print("TEST_C_PICK_PLACE:", json.dumps(report["test_c_pick_place"]), flush=True)
    finally:
        session.close()

    (out_dir / "selftest_report.json").write_text(json.dumps(report, indent=2))
    print("SELFTEST_SAVED", out_dir / "selftest_report.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
