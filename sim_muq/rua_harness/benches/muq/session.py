"""Episode session for single-wrist-camera FR3C + DexHand021 S."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..pose import shown_angles
from ..session import ArmSession
from . import protocol as P
from .host import MuQHost

ROOT = Path(__file__).resolve().parents[4]


class MuQSession(ArmSession):
    bench = "muq"
    proxy = "rua_harness.benches.muq.proxy"
    server_module = "rua_harness.benches.muq.server"
    host_class = MuQHost

    def __init__(self, info: dict[str, Any], *, python: str, env_file: str | None = None,
                 egl_device: str | None = None, size: int = P.IMAGE_HEIGHT):
        super().__init__(info, python=python, env_file=env_file, egl_device=egl_device, size=size)
        self.task = str(info["task_name"])
        self.seed = int(info.get("eval_seed", 1))
        if self.task not in P.TASKS:
            raise ValueError(f"Unknown muq task {self.task!r}")

    def open_args(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed}

    def record_name(self) -> str | None:
        return f"{self.task}_s{self.seed}"

    def labels(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "pose_label": self.facts.get("pose_label")}

    def prompt_dir(self) -> Path:
        return ROOT / "prompts" / "muq"

    def card(self, settings) -> tuple[str, dict]:
        f, host = self.facts, self.host
        spec = P.TASKS[self.task]
        tcp = host.start_tcp
        p, y, r = (round(v) + 0 for v in shown_angles(tcp[:3, :3]))
        xyz = ", ".join(f"{v:.3f}" for v in tcp[:3, 3])
        tgt_xyz = ", ".join(f"{v:.3f}" for v in spec["target_xyz_m"])
        lines = [
            "# Task card",
            "",
            f"Instruction: {f.get('instruction')!r}",
            f"Task: {self.task} (pose={f.get('pose_label')}, step_budget={f.get('horizon')} steps at 25 Hz)",
            f"Single wrist camera ONLY (wrist): 640x480 RGB-D mounted on the wrist. No third-person camera is available.",
            f"Start / Overview pose (robot.home() returns here): grasp point ({xyz}), pitch {p} yaw {y} roll {r}, gripper open.",
            f"Target placement reference ({spec['support_name']}): ({tgt_xyz}).",
            "Note on single wrist camera: robot.home() returns ONLY to this start overview pose above the pick station (never call robot.home() after releasing at a target station).",
            "Note on DexHand021 S: robot.gripper(open/close) executes pre-grasp open -> coordinated 3-finger flexion -> contact force grasp.",
        ]
        attach = [("wrist", self.first["wrist"])] if "wrist" in self.first else []
        return "\n".join(lines), {"images": attach}

    def conclude(self, timeout_s: float) -> dict | None:
        metrics = None
        if self.server is not None and not self.failure:
            try:
                metrics = self.call("evaluate")["metrics"]
                self.status["success"] = bool(metrics.get("physical_pass"))
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"evaluate: {exc}")
        self.finished = True
        verdict = self.verdict or {}
        if metrics is not None:
            verdict["metrics"] = metrics
        return verdict
