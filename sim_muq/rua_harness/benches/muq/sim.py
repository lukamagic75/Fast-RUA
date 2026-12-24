"""MuJoCo simulator backend for FR3C + DexHand021 S with single wrist camera (D435i / wrist_rgb)."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import protocol as P


class MuQSim:
    """Single-episode MuJoCo simulation for FR3C 6-DoF arm + DexHand021 S + wrist_rgb."""

    def __init__(self, task: str, seed: int, width: int = P.IMAGE_WIDTH, height: int = P.IMAGE_HEIGHT):
        if task not in P.TASKS:
            raise ValueError(f"Unknown muq task {task!r}; expected one of {list(P.TASKS)}")
        self.task = task
        self.spec = dict(P.TASKS[task])
        self.seed = int(seed)
        self.width = int(width)
        self.height = int(height)

        self.model = mujoco.MjModel.from_xml_path(P.SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[3:] = 0  # hide collision geoms in RGB/depth/seg

        self.n_substeps = max(1, int(round(P.STEP_S / float(self.model.opt.timestep))))
        self.horizon = P.HORIZON
        self.steps = 0
        self.success = False
        self.timings = {"physics_s": 0.0, "observation_s": 0.0}
        self._log_rows: list[list[float]] = []

        self._init_ids()
        self._hand_channels = np.zeros(4, dtype=float)  # normalized [f1, f2, f3, spread] in [0, 1]
        self._grip_goal = 1.0  # 1.0 = open, 0.0 = close
        self._holding_active = False
        self._held_width_m = 0.08
        self._force_filtered = np.zeros(3, dtype=float)
        self._carry_target_forces = np.zeros(3, dtype=float)
        self._start_tray_pos = np.zeros(3, dtype=float)
        self._max_lift_m = 0.0
        self._max_penetration = {"robot_env": 0.0, "obj_env": 0.0, "hand_obj": 0.0}
        self._nonhand_robot_contact = False
        self._solver_warnings = 0
        self._tail_samples: deque[dict[str, Any]] = deque(maxlen=25)
        self._start_obj_z = 0.0
        self.home_joints = np.zeros(6, dtype=float)
        self.start_tcp = np.eye(4, dtype=float)
        self.facts: dict[str, Any] = {}
        self._arm_ctrl_hold = np.zeros(6, dtype=float)

    def _init_ids(self) -> None:
        m = self.model
        self.arm_qpos = np.array([m.jnt_qposadr[m.joint(n).id] for n in P.ARM_JOINTS], dtype=int)
        self.arm_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in P.ARM_JOINTS], dtype=int)
        self.arm_act = np.array([m.actuator(n).id for n in P.ARM_ACTUATORS], dtype=int)
        self.arm_limits = np.asarray(m.actuator_ctrlrange[self.arm_act], dtype=float)

        self.hand_act = np.array([m.actuator(n).id for n in P.HAND_ACTUATORS], dtype=int)
        self.site_id = m.site("step56_grasp").id
        self.cam_id = m.camera(P.CAMERAS["wrist"]).id
        self.base_id = m.body("base_link").id
        self.shoulder_id = m.body("shoulder_Link").id
        self.obj_body_id = m.body(self.spec["object_body"]).id
        self.support_body_id = m.body(self.spec["support_body"]).id

        # Freejoint qpos indices for UAV (unity_0050) and tray (unity_0051)
        self.uav_qpos_adr = int(m.jnt_qposadr[m.joint("unity_0050_free").id])
        self.tray_qpos_adr = int(m.jnt_qposadr[m.joint("unity_0051_free").id])

        # Group body IDs for contact/penetration auditing
        self.robot_arm_bodies = set()
        self.hand_bodies = set()
        self.finger_bodies: dict[int, set[int]] = {1: set(), 2: set(), 3: set()}
        self.robot_geoms_list = []

        for b in range(m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname in ("base_link", "shoulder_Link", "upperarm_Link", "forearm_Link",
                         "wrist1_Link", "wrist2_Link", "wrist3_Link", "d435i_body",
                         "d435i_bracket", "d435i_rgb_optical"):
                self.robot_arm_bodies.add(b)
            elif bname.startswith("hand_"):
                self.hand_bodies.add(b)
                if bname.startswith("hand_link_f_1_"):
                    self.finger_bodies[1].add(b)
                elif bname.startswith("hand_link_f_2_"):
                    self.finger_bodies[2].add(b)
                elif bname.startswith("hand_link_f_3_"):
                    self.finger_bodies[3].add(b)

        all_robot_bodies = self.robot_arm_bodies | self.hand_bodies
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in all_robot_bodies:
                self.robot_geoms_list.append(g)
        self.robot_geoms = np.array(sorted(self.robot_geoms_list), dtype=np.int64)

        self.obj_bodies = self._subtree_bodies(self.obj_body_id)
        self.support_bodies = self._subtree_bodies(self.support_body_id)
        self.all_robot_bodies = all_robot_bodies

    def _subtree_bodies(self, root_id: int) -> set[int]:
        out = {root_id}
        changed = True
        while changed:
            changed = False
            for b in range(self.model.nbody):
                if b not in out and int(self.model.body_parentid[b]) in out:
                    out.add(b)
                    changed = True
        return out

    # -- reset & state -----------------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, P.INSPECTION_KEYFRAME)

        # Optional per-pair starting object placement (pair_2 leaves UAV on curving station; pair_3 / pair_4)
        if self.task == "pair_2":
            adr = self.uav_qpos_adr
            self.data.qpos[adr : adr + 3] = P.TASKS["pair_1"]["target_xyz_m"]
            self.data.qpos[adr + 3 : adr + 7] = P.TASKS["pair_1"]["target_quat_wxyz"]
        if "start_object_xyz_m" in self.spec:
            adr = self.uav_qpos_adr
            self.data.qpos[adr : adr + 3] = self.spec["start_object_xyz_m"]
            self.data.qpos[adr + 3 : adr + 7] = self.spec["start_object_quat_wxyz"]
        if "start_tray_xyz_m" in self.spec:
            adr = self.tray_qpos_adr
            self.data.qpos[adr : adr + 3] = self.spec["start_tray_xyz_m"]
            self.data.qpos[adr + 3 : adr + 7] = self.spec["start_tray_quat_wxyz"]

        # Apply registered perturbation on the target freejoint (UAV for pair_1/3/4, tray for pair_2)
        pose_label, dx_m, dy_m, yaw_rad = P.perturbation_for_seed(self.seed)
        if self.task in ("pair_1", "pair_2"):
            adr = self.tray_qpos_adr if self.task == "pair_2" else self.uav_qpos_adr
            self.data.qpos[adr] += dx_m
            self.data.qpos[adr + 1] += dy_m
            q_cur = self.data.qpos[adr + 3 : adr + 7].copy()  # wxyz
            r_cur = Rotation.from_quat([q_cur[1], q_cur[2], q_cur[3], q_cur[0]])
            r_new = Rotation.from_euler("z", yaw_rad) * r_cur
            xyzw = r_new.as_quat()
            self.data.qpos[adr + 3 : adr + 7] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]

        station = self.spec["overview_station"]
        q_ov = np.array(P.OVERVIEW_JOINTS[station], dtype=float)
        self.data.qpos[self.arm_qpos] = q_ov
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.arm_act] = q_ov
        self._arm_ctrl_hold = q_ov.copy()
        self._hand_channels[:] = 0.0
        self.data.ctrl[self.hand_act] = 0.0
        self._grip_goal = 1.0
        self._holding_active = False
        self._held_width_m = 0.08
        self._force_filtered[:] = 0.0
        self._carry_target_forces[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Settle initial contacts without counting toward episode budget
        for _ in range(P.SETTLE_STEPS):
            self._physics_step()
        self._start_tray_pos = self.support_pose()[0].copy()

        self.steps = 0
        self.success = False
        self._log_rows.clear()
        self._tail_samples.clear()
        self._max_lift_m = 0.0
        self._max_penetration = {"robot_env": 0.0, "obj_env": 0.0, "hand_obj": 0.0}
        self._nonhand_robot_contact = False
        self._solver_warnings = 0
        self._start_obj_z = float(self.data.xpos[self.obj_body_id][2])
        self.home_joints = self.arm_joints()
        self.start_tcp = self.tcp()

        self.facts = {
            "task": self.task,
            "seed": self.seed,
            "pose_label": pose_label,
            "perturbation": {"dx_mm": round(dx_m * 1000, 3), "dy_mm": round(dy_m * 1000, 3), "yaw_deg": round(math.degrees(yaw_rad), 3)},
            "instruction": self.spec["instruction"],
            "object_body": self.spec["object_body"],
            "support_body": self.spec["support_body"],
            "horizon": self.horizon,
            "step_s": P.STEP_S,
            "camera_mode": "single_wrist_only",
            "camera_calibration": P.CAMERA_CONFIGS["sim_131"],
        }
        return self.facts

    # -- poses & proprio ---------------------------------------------------------------------------
    def arm_joints(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.arm_qpos], dtype=float).copy()

    def shoulder(self) -> np.ndarray:
        return np.asarray(self.data.xpos[self.shoulder_id], dtype=float).copy()

    def link0(self) -> np.ndarray:
        T = np.eye(4, dtype=float)
        T[:3, :3] = self.data.xmat[self.base_id].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.base_id]
        return T

    def site_pose(self) -> np.ndarray:
        T = np.eye(4, dtype=float)
        T[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.site_id]
        return T

    def tcp(self) -> np.ndarray:
        pose = self.site_pose()
        pose[:3, :3] = pose[:3, :3] @ P.SITE_TO_TOOL
        return pose

    def object_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self.data.xpos[self.obj_body_id], dtype=float).copy()
        mat = np.asarray(self.data.xmat[self.obj_body_id].reshape(3, 3), dtype=float).copy()
        return pos, mat

    def support_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self.data.xpos[self.support_body_id], dtype=float).copy()
        mat = np.asarray(self.data.xmat[self.support_body_id].reshape(3, 3), dtype=float).copy()
        return pos, mat

    def finger_width(self) -> float:
        if self._grip_goal >= 0.5:
            open_share = 1.0 - float(np.mean(self._hand_channels[:3]))
            return max(0.0, min(0.08, 0.08 * open_share))
        if self._holding_active:
            return self._held_width_m
        return 0.0

    def proprio(self) -> dict[str, Any]:
        return {"tcp": self.tcp(), "width": self.finger_width(), "joints": self.arm_joints()}

    # -- contact / physics auditing ----------------------------------------------------------------
    def _sample_finger_forces(self) -> np.ndarray:
        m, d = self.model, self.data
        forces = np.zeros(3, dtype=float)
        f_buf = np.zeros(6, dtype=float)
        for i in range(d.ncon):
            con = d.contact[i]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            if (b1 in self.hand_bodies and b2 in self.obj_bodies) or (b2 in self.hand_bodies and b1 in self.obj_bodies):
                hb = b1 if b1 in self.hand_bodies else b2
                mujoco.mj_contactForce(m, d, i, f_buf)
                fn = max(0.0, float(f_buf[0]))
                for fid in (1, 2, 3):
                    if hb in self.finger_bodies[fid]:
                        forces[fid - 1] += fn
        return forces

    def _hand_feedback_step(self, acquiring: bool, all_contact: bool, target_forces: np.ndarray) -> bool:
        measured = self._sample_finger_forces()
        self._force_filtered += min(1.0, P.STEP_S / 0.03) * (measured - self._force_filtered)
        if acquiring and bool(np.all(self._force_filtered >= 0.5)):
            all_contact = True
        if acquiring and not all_contact:
            delta = np.where(self._force_filtered < 0.5, 0.06, 0.0)
        else:
            delta = np.clip(0.02 * (target_forces - self._force_filtered), -0.06, 0.06)
        self._hand_channels[:3] = np.clip(self._hand_channels[:3] + P.STEP_S * delta, 0.0, 0.85)
        return all_contact

    def _physics_step(self) -> None:
        # UAV (unity_0050) uses active force_teacher carry feedback; tray (unity_0051) stays fixed_at_close.
        if (self._holding_active and self._grip_goal < 0.5
                and self.spec["object_body"] == "unity_0050"
                and np.any(self._carry_target_forces > 0.0)):
            self._hand_feedback_step(acquiring=False, all_contact=True, target_forces=self._carry_target_forces)
        self.data.ctrl[self.hand_act] = self._hand_channels * P.HAND_ACT_SIGNS
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        if any(self.data.warning.number > 0):
            self._solver_warnings += int(np.sum(self.data.warning.number))

    def _sample_contacts(self) -> dict[str, Any]:
        m, d = self.model, self.data
        forces = {1: 0.0, 2: 0.0, 3: 0.0}
        obj_support_force = 0.0
        obj_hand_force = 0.0
        f_buf = np.zeros(6, dtype=float)

        for i in range(d.ncon):
            con = d.contact[i]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            pen = max(0.0, -float(con.dist))
            in_robot1, in_robot2 = b1 in self.all_robot_bodies, b2 in self.all_robot_bodies
            in_obj1, in_obj2 = b1 in self.obj_bodies, b2 in self.obj_bodies
            in_hand1, in_hand2 = b1 in self.hand_bodies, b2 in self.hand_bodies

            if (in_robot1 and not in_robot2 and not in_obj2) or (in_robot2 and not in_robot1 and not in_obj1):
                self._max_penetration["robot_env"] = max(self._max_penetration["robot_env"], pen)
            if (in_obj1 and not in_robot2) or (in_obj2 and not in_robot1):
                self._max_penetration["obj_env"] = max(self._max_penetration["obj_env"], pen)
            if (in_hand1 and in_obj2) or (in_hand2 and in_obj1):
                self._max_penetration["hand_obj"] = max(self._max_penetration["hand_obj"], pen)
            if (b1 in self.robot_arm_bodies and in_obj2) or (b2 in self.robot_arm_bodies and in_obj1):
                self._nonhand_robot_contact = True

            mujoco.mj_contactForce(m, d, i, f_buf)
            fn = max(0.0, float(f_buf[0]))
            if (in_hand1 and in_obj2) or (in_hand2 and in_obj1):
                obj_hand_force += fn
                hb = b1 if in_hand1 else b2
                for fid, fb in self.finger_bodies.items():
                    if hb in fb:
                        forces[fid] += fn
            if (in_obj1 and b2 in self.support_bodies) or (in_obj2 and b1 in self.support_bodies):
                obj_support_force += fn

        return {
            "finger_forces": forces,
            "obj_hand_force": obj_hand_force,
            "obj_support_force": obj_support_force,
        }

    def _record_step(self) -> dict[str, Any]:
        self.steps += 1
        cinfo = self._sample_contacts()
        pos, mat = self.object_pose()
        lift = float(pos[2] - self._start_obj_z)
        if lift > self._max_lift_m:
            self._max_lift_m = lift

        # Monitor slip if holding
        if self._holding_active and self._grip_goal < 0.5:
            ff = cinfo["finger_forces"]
            if cinfo["obj_hand_force"] < 0.02 and max(ff.values()) < 0.02:
                self._held_width_m = 0.0  # trigger ArmHost slip note if object fell

        tcp = self.tcp()
        rotvec = Rotation.from_matrix(tcp[:3, :3]).as_rotvec()
        self._log_rows.append([
            float(self.steps),
            float(tcp[0, 3]), float(tcp[1, 3]), float(tcp[2, 3]),
            float(rotvec[0]), float(rotvec[1]), float(rotvec[2]),
            float(self.finger_width()),
        ])

        vel_lin = np.zeros(3)
        vel_ang = np.zeros(3)
        adr = self.uav_qpos_adr if self.spec["object_body"] == "unity_0050" else self.tray_qpos_adr
        # For freejoint, dof addr aligns with joint_dofadr
        jname = "unity_0050_free" if self.spec["object_body"] == "unity_0050" else "unity_0051_free"
        dadr = int(self.model.jnt_dofadr[self.model.joint(jname).id])
        vel_lin = self.data.qvel[dadr : dadr + 3].copy()
        vel_ang = self.data.qvel[dadr + 3 : dadr + 6].copy()

        self._tail_samples.append({
            "pos": pos.copy(),
            "mat": mat.copy(),
            "lin_vel": float(np.linalg.norm(vel_lin)),
            "ang_vel": float(np.linalg.norm(vel_ang)),
            "obj_hand_force": cinfo["obj_hand_force"],
            "obj_support_force": cinfo["obj_support_force"],
        })
        return cinfo

    def take_history(self) -> list[list[float]]:
        rows = list(self._log_rows)
        self._log_rows.clear()
        return rows

    # -- 6-DoF DLS Inverse Kinematics -------------------------------------------------------------
    def _solve_ik_from(self, pos: np.ndarray, R_site: np.ndarray, q_seed: np.ndarray,
                       iters: int = 150, damping: float = 1e-4, step_lim: float = 0.08) -> tuple[np.ndarray, float, float]:
        q = np.clip(np.asarray(q_seed, dtype=float), self.arm_limits[:, 0], self.arm_limits[:, 1])
        sd = self._ik_data
        jp = np.zeros((3, self.model.nv), dtype=float)
        jr = np.zeros((3, self.model.nv), dtype=float)
        for _ in range(iters):
            sd.qpos[self.arm_qpos] = q
            mujoco.mj_kinematics(self.model, sd)
            mujoco.mj_comPos(self.model, sd)
            ep = pos - sd.site_xpos[self.site_id]
            er = Rotation.from_matrix(R_site @ sd.site_xmat[self.site_id].reshape(3, 3).T).as_rotvec()
            if float(np.linalg.norm(ep)) < 1e-4 and float(np.linalg.norm(er)) < 1e-3:
                break
            mujoco.mj_jacSite(self.model, sd, jp, jr, self.site_id)
            J = np.vstack([jp[:, self.arm_dof], jr[:, self.arm_dof]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), np.r_[ep, er])
            nrm = float(np.max(np.abs(dq)))
            if nrm > step_lim:
                dq = dq * (step_lim / nrm)
            q = np.clip(q + dq, self.arm_limits[:, 0], self.arm_limits[:, 1])
        sd.qpos[self.arm_qpos] = q
        mujoco.mj_kinematics(self.model, sd)
        ep_final = float(np.linalg.norm(pos - sd.site_xpos[self.site_id]))
        er_final = float(np.linalg.norm(Rotation.from_matrix(R_site @ sd.site_xmat[self.site_id].reshape(3, 3).T).as_rotvec()))
        return q, ep_final, er_final

    def solve_ik(self, tool_pose: np.ndarray, q_seed: np.ndarray | None = None,
                 allow_multiseed: bool = True) -> dict[str, Any]:
        tool_pose = np.asarray(tool_pose, dtype=float)
        pos = tool_pose[:3, 3]
        R_site = tool_pose[:3, :3] @ P.SITE_TO_TOOL.T
        q_cur = self.arm_joints() if q_seed is None else np.asarray(q_seed, dtype=float)

        best_q, best_ep, best_er = self._solve_ik_from(pos, R_site, q_cur)
        if (best_ep > 1e-3 or best_er > 1e-2) and allow_multiseed:
            seeds = sorted(P.STATION_SEEDS, key=lambda s: float(np.linalg.norm(np.asarray(s) - q_cur)))
            for s in seeds:
                q_s, ep_s, er_s = self._solve_ik_from(pos, R_site, np.asarray(s, dtype=float))
                if (ep_s + 0.1 * er_s) < (best_ep + 0.1 * best_er):
                    best_q, best_ep, best_er = q_s, ep_s, er_s
                    if best_ep < 1e-4 and best_er < 1e-3:
                        break

        ok = best_ep < 2e-3 and best_er < 2e-2
        margin = float(min(np.min(best_q - self.arm_limits[:, 0]), np.min(self.arm_limits[:, 1] - best_q)))
        return {
            "ok": ok,
            "q": best_q,
            "err_m": best_ep,
            "err_deg": math.degrees(best_er),
            "limit_margin": margin,
            "why": "" if ok else f"IK residual {best_ep*1000:.1f} mm, {math.degrees(best_er):.1f} deg",
        }

    def check_reach(self, tool_pose: np.ndarray) -> dict[str, Any]:
        res = self.solve_ik(tool_pose)
        return {
            "ok": bool(res["ok"]),
            "err_m": float(res["err_m"]),
            "err_deg": float(res["err_deg"]),
            "limit_margin": float(res["limit_margin"]),
            "why": res["why"],
        }

    def _at_limit(self) -> list[list[Any]]:
        q = self.arm_joints()
        out = []
        tol = math.radians(1.0)
        for k in range(6):
            if q[k] - self.arm_limits[k, 0] < tol:
                out.append([k + 1, "low"])
            elif self.arm_limits[k, 1] - q[k] < tol:
                out.append([k + 1, "high"])
        return out

    # -- motion execution --------------------------------------------------------------------------
    def _move_joints(self, q_target: np.ndarray, speed_scale: float = 1.0) -> tuple[int, bool]:
        q_start = self._arm_ctrl_hold.copy() if np.any(self._arm_ctrl_hold) else self.arm_joints()
        dq_total = q_target - q_start
        max_dq = float(np.max(np.abs(dq_total)))
        max_step_rad = 0.35 * P.STEP_S * max(0.1, min(2.0, speed_scale))
        n_steps = max(4, int(math.ceil(max_dq / max(1e-5, max_step_rad))))
        n_steps = min(n_steps, max(1, self.horizon - self.steps))
        blocked = False
        used = 0
        for s in range(1, n_steps + 1):
            if self.over:
                break
            alpha = 0.5 * (1.0 - math.cos(math.pi * s / n_steps))  # smooth cosine ramp
            q_cmd = np.clip(q_start + alpha * dq_total, self.arm_limits[:, 0], self.arm_limits[:, 1])
            self.data.ctrl[self.arm_act] = q_cmd
            self._arm_ctrl_hold = q_cmd.copy()
            self._physics_step()
            self._record_step()
            used += 1
            if self._max_penetration["robot_env"] > 0.002 or self._nonhand_robot_contact:
                blocked = True
                break
        # Hold briefly to settle servo lag
        for _ in range(min(4, max(0, self.horizon - self.steps))):
            if blocked:
                break
            self.data.ctrl[self.arm_act] = q_target
            self._arm_ctrl_hold = q_target.copy()
            self._physics_step()
            self._record_step()
            used += 1
        return used, blocked

    def _joint_trim(self, q_goal: np.ndarray, p1: np.ndarray, R1: np.ndarray, max_steps: int = 20) -> int:
        q_int = np.zeros(6, dtype=float)
        used = 0
        for _ in range(min(max_steps, max(0, self.horizon - self.steps))):
            if self.over:
                break
            tcp_c = self.tcp()
            ep_c = p1 - tcp_c[:3, 3]
            er_c = Rotation.from_matrix(R1 @ tcp_c[:3, :3].T).as_rotvec()
            if float(np.linalg.norm(ep_c)) < 0.002 and float(np.linalg.norm(er_c)) < math.radians(1.0):
                break
            q_int = np.clip(q_int + 0.35 * (q_goal - self.arm_joints()), -0.06, 0.06)
            q_cmd = np.clip(q_goal + q_int, self.arm_limits[:, 0], self.arm_limits[:, 1])
            self.data.ctrl[self.arm_act] = q_cmd
            self._arm_ctrl_hold = q_cmd.copy()
            self._physics_step()
            self._record_step()
            used += 1
        return used

    def goto(self, tool_pose: np.ndarray, grip: float | None = None, dry_run: bool = False,
             speed: float | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            tool_pose = np.asarray(tool_pose, dtype=float)
            reach = self.check_reach(tool_pose)
            if not reach["ok"] or dry_run:
                return {"moved": False, "dry_run": bool(dry_run), "reach": reach}
            if self.over:
                return {"moved": False, "reach": reach, "over": True}

            if grip is not None:
                self._apply_grip_target(float(grip))

            q_cur = self.arm_joints()
            start_tcp = self.tcp()
            p0, R0 = start_tcp[:3, 3], start_tcp[:3, :3]
            p1, R1 = tool_pose[:3, 3], tool_pose[:3, :3]
            dist = float(np.linalg.norm(p1 - p0))
            ang = float(np.linalg.norm(Rotation.from_matrix(R1 @ R0.T).as_rotvec()))
            v_lin = 0.20 if speed is None else max(0.02, min(0.30, float(speed)))
            v_rot = math.radians(60.0) * (v_lin / 0.20)
            n_cart = max(4, int(math.ceil(max(dist / v_lin, ang / v_rot) / P.STEP_S)))

            # Plan Cartesian waypoints with continuous IK from q_cur
            ik_goal = self.solve_ik(tool_pose, q_seed=q_cur, allow_multiseed=True)
            q_end = ik_goal["q"]
            xy_dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            direct_ok = (float(np.linalg.norm(q_end - q_cur)) < 2.2) and (xy_dist <= 0.04)
            q_waypoints: list[np.ndarray] = []

            if direct_ok:
                q_prev = q_cur.copy()
                rot_rel = Rotation.from_matrix(R1 @ R0.T).as_rotvec()
                for k in range(1, n_cart + 1):
                    alpha = k / n_cart
                    p_k = (1.0 - alpha) * p0 + alpha * p1
                    R_k = Rotation.from_rotvec(alpha * rot_rel).as_matrix() @ R0
                    T_k = np.eye(4); T_k[:3, :3] = R_k; T_k[:3, 3] = p_k
                    ik_k = self.solve_ik(T_k, q_seed=q_prev, allow_multiseed=False)
                    if not ik_k["ok"]:
                        direct_ok = False
                        break
                    q_waypoints.append(ik_k["q"])
                    q_prev = ik_k["q"]

            used = 0
            blocked = False
            if direct_ok and q_waypoints:
                # Enforce max joint speed 0.35 rad/s across consecutive waypoints
                max_step_rad = 0.35 * P.STEP_S
                q_prev = q_cur.copy()
                for q_wp in q_waypoints:
                    dq = q_wp - q_prev
                    sub = max(1, int(math.ceil(float(np.max(np.abs(dq))) / max_step_rad)))
                    for j in range(1, sub + 1):
                        if self.over:
                            break
                        q_cmd = q_prev + (j / sub) * dq
                        self.data.ctrl[self.arm_act] = q_cmd
                        self._arm_ctrl_hold = q_cmd.copy()
                        self._physics_step()
                        self._record_step()
                        used += 1
                        if self._max_penetration["robot_env"] > 0.002 or self._nonhand_robot_contact:
                            blocked = True
                            break
                    if blocked or self.over:
                        break
                    q_prev = q_wp
                if not blocked and not self.over:
                    used += self._joint_trim(q_waypoints[-1], p1, R1, max_steps=20)
            else:
                speed_scale = 1.0 if speed is None else float(speed) / 0.20
                used, blocked = self._move_joints(q_end, speed_scale=speed_scale)
                if not blocked and not self.over:
                    used += self._joint_trim(q_end, p1, R1, max_steps=20)

            tcp_now = self.tcp()
            err_m = float(np.linalg.norm(tcp_now[:3, 3] - p1))
            err_deg = math.degrees(float(np.linalg.norm(Rotation.from_matrix(R1 @ tcp_now[:3, :3].T).as_rotvec())))
            reached = (not blocked) and (err_m < 0.006) and (err_deg < 3.0)
            return {
                "moved": True,
                "reach": reach,
                "reached": reached,
                "blocked": blocked,
                "stalled": False,
                "err_m": err_m,
                "err_deg": err_deg,
                "steps": used,
                "at_limit": self._at_limit(),
            }
        finally:
            self.timings["physics_s"] += time.perf_counter() - t0

    def arc(self, center: np.ndarray, axis: np.ndarray, angle: float, grip: float | None = None,
            dry_run: bool = False, speed: float | None = None) -> dict[str, Any]:
        start = self.tcp()
        rot = Rotation.from_rotvec(angle * (axis / np.linalg.norm(axis))).as_matrix()
        end = np.eye(4)
        end[:3, :3] = rot @ start[:3, :3]
        end[:3, 3] = center + rot @ (start[:3, 3] - center)
        res = self.goto(end, grip=grip, dry_run=dry_run, speed=speed)
        res["end"] = end
        return res

    def home(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            used, blocked = self._move_joints(self.home_joints, speed_scale=1.0)
            tcp_now = self.tcp()
            home_m = float(np.linalg.norm(tcp_now[:3, 3] - self.start_tcp[:3, 3]))
            home_deg = math.degrees(float(np.linalg.norm(
                Rotation.from_matrix(self.start_tcp[:3, :3] @ tcp_now[:3, :3].T).as_rotvec())))
            return {
                "goal": self.start_tcp.copy(),
                "home_m": home_m,
                "home_deg": home_deg,
                "steps": used,
                "blocked": blocked,
                "jammed": False,
                "at_limit": self._at_limit(),
            }
        finally:
            self.timings["physics_s"] += time.perf_counter() - t0

    def wait(self, n: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            q_hold = self._arm_ctrl_hold.copy() if np.any(self._arm_ctrl_hold) else self.arm_joints()
            used = 0
            min_lift = float(self.spec["min_lift_m"])
            for _ in range(int(n)):
                if self.over:
                    break
                self.data.ctrl[self.arm_act] = q_hold
                self._physics_step()
                cinfo = self._record_step()
                used += 1
                if (
                    not self._holding_active
                    and len(self._tail_samples) >= 12
                    and self._max_lift_m >= min_lift
                    and cinfo["obj_support_force"] > 0.0
                    and cinfo["obj_hand_force"] <= 0.01
                ):
                    if self.evaluate_metrics()["physical_pass"]:
                        break
            return {"steps": used}
        finally:
            self.timings["physics_s"] += time.perf_counter() - t0

    # -- DexHand021 S gripper primitive ------------------------------------------------------------
    def _apply_grip_target(self, opening: float) -> None:
        self._grip_goal = max(0.0, min(1.0, float(opening)))
        if self._grip_goal >= 0.5:
            open_ch = max(0.0, 1.0 - self._grip_goal)
            self._hand_channels[:] = np.array([open_ch, open_ch, open_ch, 0.0])
            self._holding_active = False
            self._carry_target_forces[:] = 0.0
            self._force_filtered[:] = 0.0
            self._held_width_m = 0.08 * self._grip_goal

    def gripper(self, opening: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            g = max(0.0, min(1.0, float(opening)))
            self._grip_goal = g
            q_hold = self._arm_ctrl_hold.copy() if np.any(self._arm_ctrl_hold) else self.arm_joints()
            used = 0

            if g >= 0.5:
                # Open / release phase
                self._holding_active = False
                self._carry_target_forces[:] = 0.0
                self._force_filtered[:] = 0.0
                target_ch = np.array([1.0 - g, 1.0 - g, 1.0 - g, 0.0], dtype=float)
                start_ch = self._hand_channels.copy()
                n_open = 15
                for k in range(1, n_open + 1):
                    if self.over:
                        break
                    self._hand_channels = start_ch + (k / n_open) * (target_ch - start_ch)
                    self.data.ctrl[self.arm_act] = q_hold
                    self._physics_step()
                    self._record_step()
                    used += 1
                self._held_width_m = 0.08 * g
                arm_level = 1.0 - 2.0 * g
                return {
                    "width": self._held_width_m,
                    "level": arm_level,
                    "goal": arm_level,
                    "steps": used,
                    "contact_forces": [0.0, 0.0, 0.0],
                }

            # Closing primitive matching step5/6 grasp_control:
            # 12-step precontact ramp -> 0.06 rad/s wait_for_all_contacts (>=0.5N) -> closed-loop force tracking
            is_uav = self.spec["object_body"] == "unity_0050"
            target_forces = np.array([5.5, 2.8, 2.8] if is_uav else [5.0, 2.5, 2.5], dtype=float)
            self._holding_active = False
            self._carry_target_forces[:] = 0.0
            self._force_filtered[:] = 0.0

            precontact = np.array([0.10, 0.20, 0.20], dtype=float)
            start_ch = self._hand_channels[:3].copy()
            if np.any(start_ch < precontact):
                for k in range(1, 13):
                    if self.over:
                        break
                    self._hand_channels[:3] = np.clip(start_ch + (k / 12.0) * np.maximum(0.0, precontact - start_ch), 0.0, 0.85)
                    self.data.ctrl[self.arm_act] = q_hold
                    self._physics_step()
                    self._record_step()
                    used += 1

            all_contact = False
            settled_steps = 0
            max_close_steps = min(160, max(10, self.horizon - self.steps))
            last_ff = {1: 0.0, 2: 0.0, 3: 0.0}

            for _ in range(max_close_steps):
                if self.over:
                    break
                all_contact = self._hand_feedback_step(acquiring=True, all_contact=all_contact, target_forces=target_forces)
                self.data.ctrl[self.arm_act] = q_hold
                self._physics_step()
                cinfo = self._record_step()
                used += 1
                last_ff = cinfo["finger_forces"]
                if all_contact and bool(np.all(self._force_filtered >= 0.85 * target_forces)):
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                else:
                    settled_steps = 0

            # Determine stable grasp
            opposing = (last_ff[1] > 0.1) and (last_ff[2] > 0.1 or last_ff[3] > 0.1)
            any_strong = sum(1 for v in last_ff.values() if v > 0.1) >= 2
            if opposing or any_strong:
                self._holding_active = True
                self._carry_target_forces[:] = target_forces
                mean_flex = float(np.mean(self._hand_channels[:3]))
                self._held_width_m = max(0.015, 0.08 * (1.0 - mean_flex))
            else:
                self._holding_active = False
                self._carry_target_forces[:] = 0.0
                self._held_width_m = 0.0

            arm_level = 1.0 - 2.0 * g
            return {
                "width": self._held_width_m,
                "level": arm_level,
                "goal": arm_level,
                "steps": used,
                "contact_forces": [round(last_ff[1], 3), round(last_ff[2], 3), round(last_ff[3], 3)],
            }
        finally:
            self.timings["physics_s"] += time.perf_counter() - t0

    # -- single wrist camera observation -----------------------------------------------------------
    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        return self._renderer

    def camera(self) -> dict[str, Any]:
        pose = np.eye(4, dtype=float)
        pose[:3, :3] = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        pose[:3, 3] = self.data.cam_xpos[self.cam_id]
        fovy = math.radians(float(self.model.cam_fovy[self.cam_id]))
        focal = 0.5 * self.height / math.tan(0.5 * fovy)
        return {"pose": pose, "focal": focal, "width": self.width, "height": self.height}

    def observe(self, cams=None, robot_mask: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            r = self._ensure_renderer()
            r.disable_depth_rendering()
            r.disable_segmentation_rendering()
            r.update_scene(self.data, camera=P.CAMERAS["wrist"], scene_option=self._scene_opt)
            rgb = np.ascontiguousarray(r.render(), dtype=np.uint8)

            r.enable_depth_rendering()
            r.update_scene(self.data, camera=P.CAMERAS["wrist"], scene_option=self._scene_opt)
            dep = np.asarray(r.render(), dtype=np.float32)
            r.disable_depth_rendering()
            dep = np.where((dep >= 0.02) & (dep <= 8.0), dep, np.nan).astype(np.float32)

            mask = np.zeros((self.height, self.width), dtype=bool)
            if robot_mask:
                r.enable_segmentation_rendering()
                r.update_scene(self.data, camera=P.CAMERAS["wrist"], scene_option=self._scene_opt)
                seg = r.render()
                r.disable_segmentation_rendering()
                is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                mask = np.ascontiguousarray(is_geom & np.isin(seg[..., 0], self.robot_geoms))

            return {
                "step": self.steps,
                "images": {"wrist": rgb},
                "depth": {"wrist": np.ascontiguousarray(dep)},
                "robot": {"wrist": mask},
                "cameras": {"wrist": self.camera()},
                "proprio": self.proprio(),
            }
        finally:
            self.timings["observation_s"] += time.perf_counter() - t0

    # -- metrics & status --------------------------------------------------------------------------
    def evaluate_metrics(self) -> dict[str, Any]:
        pos, mat = self.object_pose()
        tgt_pos = np.array(self.spec["target_xyz_m"], dtype=float)
        qw, qx, qy, qz = self.spec["target_quat_wxyz"]
        tgt_mat = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()

        # Dynamic target registration for pair_4 relative to settled tray pose
        if self.task == "pair_4":
            tray_pos, _ = self.support_pose()
            nom_tray = (
                self._start_tray_pos
                if np.any(self._start_tray_pos)
                else np.array(self.spec["start_tray_xyz_m"], dtype=float)
            )
            tgt_pos = tgt_pos + (tray_pos - nom_tray)

        xy_err_m = float(np.linalg.norm(pos[:2] - tgt_pos[:2]))
        z_err_m = float(abs(pos[2] - tgt_pos[2]))
        rot_err_rad = float(np.linalg.norm(Rotation.from_matrix(tgt_mat @ mat.T).as_rotvec()))

        tail = list(self._tail_samples)[-12:]  # ~0.48 s window
        if tail:
            pos_stack = np.stack([s["pos"] for s in tail])
            pos_drift = float(np.max(np.linalg.norm(pos_stack - pos_stack[0], axis=1)))
            rot_drift = float(max(
                np.linalg.norm(Rotation.from_matrix(s["mat"] @ tail[0]["mat"].T).as_rotvec()) for s in tail
            ))
            max_lin_vel = float(max(s["lin_vel"] for s in tail))
            max_ang_vel = float(max(s["ang_vel"] for s in tail))
            supported_release = all(s["obj_support_force"] > 0.0 and s["obj_hand_force"] <= 0.01 for s in tail)
            stable = (len(tail) >= 12 and pos_drift < 0.001 and rot_drift <= 0.02
                      and max_lin_vel <= 0.005 and max_ang_vel <= 0.05)
        else:
            pos_drift = rot_drift = max_lin_vel = max_ang_vel = 999.0
            supported_release = False
            stable = False

        pen_ok = (
            self._max_penetration["robot_env"] <= 0.002
            and self._max_penetration["obj_env"] <= 0.005
            and self._max_penetration["hand_obj"] <= 0.005
        )
        lift_ok = self._max_lift_m >= float(self.spec["min_lift_m"])
        xy_ok = xy_err_m <= float(self.spec["target_xy_tol_m"])
        z_ok = z_err_m <= float(self.spec["target_z_tol_m"])
        rot_ok = rot_err_rad <= float(self.spec["target_rot_tol_rad"])
        no_warn = self._solver_warnings == 0 and not self._nonhand_robot_contact

        physical_pass = bool(lift_ok and xy_ok and z_ok and rot_ok and supported_release and stable and pen_ok and no_warn)
        self.success = physical_pass
        return {
            "physical_pass": physical_pass,
            "lift_mm": round(self._max_lift_m * 1000.0, 3),
            "target_xy_mm": round(xy_err_m * 1000.0, 3),
            "target_z_mm": round(z_err_m * 1000.0, 3),
            "rot_err_rad": round(rot_err_rad, 4),
            "supported_release": supported_release,
            "stable": stable,
            "pos_drift_mm": round(pos_drift * 1000.0, 4),
            "rot_drift_rad": round(rot_drift, 4),
            "max_lin_vel_mm_s": round(max_lin_vel * 1000.0, 3),
            "max_penetration_mm": {k: round(v * 1000.0, 4) for k, v in self._max_penetration.items()},
            "nonhand_robot_contact": self._nonhand_robot_contact,
            "solver_warnings": self._solver_warnings,
            "gates": {
                "lift": lift_ok, "target_xy": xy_ok, "target_z": z_ok, "rot": rot_ok,
                "supported_release": supported_release, "stable": stable,
                "penetration": pen_ok, "no_warning": no_warn,
            },
        }

    @property
    def over(self) -> bool:
        return self.success or self.steps >= self.horizon

    def status(self) -> dict[str, Any]:
        return {
            "step": self.steps,
            "horizon": self.horizon,
            "success": self.success,
            "over": self.over,
            "timing": dict(self.timings),
        }

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001
                pass
            self._renderer = None
