"""Simulator wire RPC server for FR3C + DexHand021 S (single wrist camera)."""

from __future__ import annotations

import os
import socket
import sys
import time
from typing import Any

import numpy as np

from ..armserver import Refused, serve
from . import protocol as P
from .sim import MuQSim


class Server:
    """Wire server handling ArmHost ops against MuQSim."""

    def __init__(self) -> None:
        self.sim: MuQSim | None = None
        self.warm = False

    def handle(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        if op == "open":
            return self.open(**args)
        if op == "ping":
            return {"pid": os.getpid()}
        if self.sim is None:
            raise Refused("no episode: send open first")
        method = getattr(self, f"op_{op}", None)
        if method is None:
            raise Refused(f"unknown operation {op!r}")
        return method(**args)

    def status(self) -> dict[str, Any]:
        return self.sim.status() if self.sim is not None else {}

    def _reply(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            "result": result,
            "proprio": self.sim.proprio(),
            "log": self.sim.take_history(),
        }

    def open(self, task: str, seed: int, size: int = 480, **kwargs) -> dict[str, Any]:
        t0 = time.time()
        if self.sim is None or self.sim.task != task:
            if self.sim is not None:
                self.sim.close()
            self.sim = MuQSim(task=task, seed=int(seed), width=P.IMAGE_WIDTH, height=P.IMAGE_HEIGHT)
        facts = self.sim.reset(int(seed))
        return {
            "facts": facts,
            "start": self.sim.proprio(),
            "seconds": round(time.time() - t0, 2),
            "level": self.sim._grip_goal,
        }

    def op_observe(self, cams=None, robot_mask: bool = True) -> dict[str, Any]:
        return {"obs": self.sim.observe(cams=cams, robot_mask=bool(robot_mask))}

    def op_state(self) -> dict[str, Any]:
        return {
            "proprio": self.sim.proprio(),
            "level": self.sim._grip_goal,
            "grip_goal": self.sim._grip_goal,
        }

    def op_reach(self, pose) -> dict[str, Any]:
        return {"reach": self.sim.check_reach(np.asarray(pose, float))}

    def op_goto(self, pose, grip=None, dry_run: bool = False, speed=None) -> dict[str, Any]:
        return self._reply(self.sim.goto(np.asarray(pose, float), grip=grip, dry_run=bool(dry_run), speed=speed))

    def op_arc(self, center, axis, angle, grip=None, dry_run: bool = False, speed=None) -> dict[str, Any]:
        return self._reply(self.sim.arc(
            np.asarray(center, float), np.asarray(axis, float), float(angle),
            grip=grip, dry_run=bool(dry_run), speed=speed,
        ))

    def op_home(self) -> dict[str, Any]:
        return self._reply(self.sim.home())

    def op_gripper(self, opening) -> dict[str, Any]:
        return self._reply(self.sim.gripper(float(opening)))

    def op_wait(self, n) -> dict[str, Any]:
        n = int(n)
        if not 0 < n <= 400:
            raise Refused("wait: 1..400 steps")
        return self._reply(self.sim.wait(n))

    def op_evaluate(self) -> dict[str, Any]:
        return {"metrics": self.sim.evaluate_metrics()}

    def op_gt_poses(self) -> dict[str, Any]:
        """Ground-truth object/support poses for self-test diagnostics ONLY (never exposed to model)."""
        obj_p, obj_m = self.sim.object_pose()
        sup_p, sup_m = self.sim.support_pose()
        return {
            "object_xyz": obj_p.tolist(),
            "object_mat": obj_m.tolist(),
            "support_xyz": sup_p.tolist(),
            "support_mat": sup_m.tolist(),
            "tcp": self.sim.tcp().tolist(),
            "joints": self.sim.arm_joints().tolist(),
        }

    def op_ray_surface(self, cam_pos, ray_dir) -> dict[str, Any]:
        """Exact MuJoCo mj_ray surface intersection for back-projection verification."""
        import mujoco
        pnt = np.asarray(cam_pos, dtype=np.float64)
        vec = np.asarray(ray_dir, dtype=np.float64)
        vec = vec / np.linalg.norm(vec)
        geomid = np.array([-1], dtype=np.int32)
        dist = float(mujoco.mj_ray(self.sim.model, self.sim.data, pnt, vec, None, 1, -1, geomid))
        hit = (pnt + dist * vec).tolist() if dist >= 0 else None
        return {"dist_m": dist, "hit_xyz": hit, "geom_id": int(geomid[0])}

    def op_close(self) -> dict[str, Any]:
        sim, self.sim = self.sim, None
        if sim is not None:
            sim.close()
        return {}


if __name__ == "__main__":
    dev = os.environ.get("HEXA_EGL_DEVICE")
    if dev and dev.lower() != "cpu" and os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1":
        from .. import egl
        egl.pin(dev)
    sock = socket.socket(fileno=int(sys.argv[1]))
    try:
        serve(sock, Server())
    finally:
        sock.close()
