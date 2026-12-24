"""Tasks, initial perturbations, thresholds, and separated camera configs for FR3C + DexHand021 S."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

SCENE_XML = os.environ.get("MUQ_SCENE_XML", "assets/scene.xml")
INSPECTION_KEYFRAME = 1

STEP_S = 0.04  # 25 Hz control cycle
HORIZON = 800
REPLIES = 40
EPISODE_S = 1800.0
SETTLE_STEPS = 25

# Single wrist camera ONLY (zero third-person / base camera input)
CAMERAS = {"wrist": "wrist_rgb"}
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Tool axes in step56_grasp site frame:
#   tool_x = +Z_site (wrist -> fingertips approach)
#   tool_y = +X_site (finger opening line: F1 -> F2/F3)
#   tool_z = +Y_site (right-handed cross product)
SITE_TO_TOOL = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
], dtype=float)

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
ARM_ACTUATORS = tuple(f"{j}_position" for j in ARM_JOINTS)
HAND_ACTUATORS = ("hand_finger_1", "hand_finger_2", "hand_finger_3", "hand_spread")
HAND_ACT_SIGNS = np.array([-1.0, 1.0, 1.0, -0.5], dtype=float)  # normalized [0..1] -> ctrl

# High-altitude overview joints per station so single wrist camera sees target + workspace cleanly
OVERVIEW_JOINTS: dict[str, list[float]] = {
    "agv": [-1.21611, -1.20269, -0.41338, -2.42824, 1.56848, -1.49460],
    "curving": [-0.40090, -1.15372, -1.43326, -1.70161, 1.57659, -1.64228],
    "assembly": [1.06805, -1.02272, -1.16600, -2.09755, 1.28279, -1.12084],
}

# Verified IK seed bank from eight_001 keyframes (for reliable multi-seed DLS convergence)
STATION_SEEDS: list[list[float]] = [
    [-1.21611, -1.20269, -0.41338, -2.42824, 1.56848, -1.49460],  # AGV overview
    [-1.03810, -1.97430, -0.10420, -2.61440, 1.55350, -1.24520],  # AGV UAV pick
    [-1.07590, -2.01760, -0.06700, -2.61130, 1.59130, -2.85340],  # AGV tray pick
    [-0.28400, -1.69720, -1.49110, -1.52440, 1.56520, -2.06110],  # Curving place/pick
    [-0.29310, -1.66120, -1.53860, -1.48630, 1.57350, -2.06980],  # Curving UAV pick
    [0.79020, -1.77250, -0.77430, -2.16120, 1.57120, 2.15440],   # Assembly place
    [0.78840, -1.60210, -1.22630, -1.86950, 1.54880, -0.98230],  # Assembly pick
    [1.74800, -1.90060, -0.44600, -2.38260, 1.57510, -0.00200],  # Conveyor tray place
    [1.73710, -1.77010, -0.67110, -2.24180, 1.55850, -1.57710],  # Conveyor UAV-in-tray place
]

# Explicitly separated camera configs (sim_131 vs real_d435i are NOT interchangeable)
CAMERA_CONFIGS: dict[str, dict[str, Any]] = {
    "sim_131": {
        "camera_name": "wrist_rgb",
        "width": 640,
        "height": 480,
        "fovy_deg": 42.0,
        "T_wrist3_optical_m": {
            "t_mm": [59.926, -75.986, 43.839],
            "note": "Exact MuJoCo d435i_rgb_optical mount from simulation scene XML",
        },
    },
    "real_d435i": {
        "camera_name": "wrist_rgb",
        "width": 640,
        "height": 480,
        "fx": 605.094971,
        "fy": 604.831787,
        "cx": 335.152618,
        "cy": 249.210464,
        "T_tool_optical_m": {
            "R_diag": [-1.0, -1.0, 1.0],
            "t_mm": [32.5, -80.0, 0.0],
            "note": "Real hardware D435i (SN configured via D435I_SERIAL); DO NOT mix with sim_131",
        },
    },
}

TASKS: dict[str, dict[str, Any]] = {
    "pair_1": {
        "instruction": "pick uav from agv and place onto curving station",
        "object_body": "unity_0050",
        "object_name": "uav",
        "support_body": "unity_0010",
        "support_name": "curving station",
        "overview_station": "agv",
        "target_xyz_m": [0.19781317109563423, 0.3333794677586255, 0.14349407008863527],
        "target_quat_wxyz": [0.7071067811865476, 0.0, 0.0, 0.7071067811865476],
        "min_lift_m": 0.02,
        "target_xy_tol_m": 0.015,
        "target_z_tol_m": 0.025,
        "target_rot_tol_rad": 0.15,
    },
    "pair_2": {
        "instruction": "pick tray from agv and place onto conveyor",
        "object_body": "unity_0051",
        "object_name": "tray",
        "support_body": "unity_0058",
        "support_name": "conveyor",
        "overview_station": "agv",
        "target_xyz_m": [-0.37489256679132965, 0.03969531732254854, 0.2749999503387767],
        "target_quat_wxyz": [0.9997728868598854, -0.015149309034917518, -0.005667591185414242, -0.01387629438179539],
        "min_lift_m": 0.02,
        "target_xy_tol_m": 0.015,
        "target_z_tol_m": 0.025,
        "target_rot_tol_rad": 0.15,
    },
    "pair_3": {
        "instruction": "pick uav from curving station and place onto assembly station",
        "object_body": "unity_0050",
        "object_name": "uav",
        "support_body": "unity_0021",
        "support_name": "assembly station",
        "overview_station": "curving",
        "start_object_xyz_m": [0.19781317109563423, 0.3333794677586255, 0.14349407008863527],
        "start_object_quat_wxyz": [0.7071067811865476, 0.0, 0.0, 0.7071067811865476],
        "target_xyz_m": [-0.175328064, 0.32345, 0.23400004119873044],
        "target_quat_wxyz": [0.7071067811865476, 0.0, 0.0, -0.7071067811865476],
        "min_lift_m": 0.04,
        "target_xy_tol_m": 0.015,
        "target_z_tol_m": 0.025,
        "target_rot_tol_rad": 0.15,
    },
    "pair_4": {
        "instruction": "pick uav from assembly station and place into tray on conveyor",
        "object_body": "unity_0050",
        "object_name": "uav",
        "support_body": "unity_0051",
        "support_name": "tray on conveyor",
        "overview_station": "assembly",
        "start_object_xyz_m": [-0.175328064, 0.32345, 0.23400004119873044],
        "start_object_quat_wxyz": [0.7071067811865476, 0.0, 0.0, -0.7071067811865476],
        "start_tray_xyz_m": [-0.3728221268456177, 0.039378780478684296, 0.2752362681156449],
        "start_tray_quat_wxyz": [0.9998517568478123, 5.95027564552647e-05, 0.0016731741573790677, -0.01713961263059417],
        "target_xyz_m": [-0.3676087410344386, 0.03919799875814793, 0.3071076099526939],
        "target_quat_wxyz": [0.9998517158532246, 6.0012656628867904e-05, 0.0016662375262859678, -0.017139613658122027],
        "min_lift_m": 0.04,
        "target_xy_tol_m": 0.015,
        "target_z_tol_m": 0.025,
        "target_rot_tol_rad": 0.15,
    },
}

# Perturbations on unity_0050_free (dx_mm, dy_mm, yaw_deg) matching pi05-track3-dualcam-v1
PERTURBATIONS: dict[int, tuple[str, float, float, float]] = {
    0: ("train_131_000", 0.0, 0.0, 0.0),
    1: ("dev_131_001", 0.23, -0.13, 0.10),
    2: ("dev_131_002", -0.21, 0.11, -0.08),
    3: ("dev_131_003", 0.45, 0.85, 0.25),
    4: ("dev_131_004", -0.45, -0.85, -0.25),
    5: ("dev_131_005", 0.55, -1.20, 0.35),
    6: ("dev_131_006", -0.55, 1.20, -0.35),
    7: ("dev_131_007", 0.00, 1.45, 0.40),
    8: ("dev_131_008", 0.00, -1.45, -0.40),
    9: ("dev_131_009", 0.60, 0.35, -0.18),
    10: ("dev_131_010", -0.60, -0.35, 0.18),
    101: ("eval_131_001", 0.55, 0.25, 0.24),
    102: ("eval_131_002", -0.48, -0.31, -0.28),
    103: ("eval_131_003", 0.17, 0.52, 0.34),
}


def perturbation_for_seed(seed: int) -> tuple[str, float, float, float]:
    """Return (pose_label, dx_m, dy_m, yaw_rad) for a given integer seed."""
    if int(seed) in PERTURBATIONS:
        label, dx_mm, dy_mm, yaw_deg = PERTURBATIONS[int(seed)]
        return label, dx_mm * 1e-3, dy_mm * 1e-3, math.radians(yaw_deg)
    rng = np.random.default_rng(int(seed))
    dx_m = float(rng.uniform(-0.0007, 0.0007))
    dy_m = float(rng.uniform(-0.0016, 0.0016))
    yaw_rad = math.radians(float(rng.uniform(-0.45, 0.45)))
    return f"seed_{int(seed)}", dx_m, dy_m, yaw_rad
