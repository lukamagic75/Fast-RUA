"""Cell-side robot proxy for FR3C + DexHand021 S (single wrist camera)."""

from __future__ import annotations

from typing import Any, Callable

from ...robot import results as _perception  # noqa: F401  (loaded before the sandbox closes)
from ...robot.proxy import NotExecuted, RobotError  # noqa: F401  (the names cells catch)
from .. import results as _results  # noqa: F401


class Robot:
    """Cell-side ``robot`` for single-wrist-camera FR3C + DexHand021 S."""

    def __init__(self, call: Callable[[str, tuple, dict], Any]):
        self._call = call

    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False):
        """Move the grasp point to ``xyz`` (or by ``by``) with tool angles (pitch/yaw/roll in deg)."""
        return self._call("goto", (xyz,), dict(by=by, pitch=pitch, yaw=yaw, roll=roll,
                                               grip=grip, speed=speed, dry_run=dry_run))

    def arc(self, center, angle, *, axis=(0.0, 0.0, 1.0), grip=None, speed=None, dry_run=False):
        """Turn the hand by ``angle`` deg around ``axis`` through ``center``."""
        return self._call("arc", (center, angle), dict(axis=axis, grip=grip, speed=speed, dry_run=dry_run))

    def gripper(self, opening):
        """Drive DexHand021 S 3-finger dexterous hand: open, close or 0..1."""
        return self._call("gripper", (opening,), {})

    def home(self):
        """Return to the high-altitude overview pose (so the single wrist camera sees the workspace)."""
        return self._call("home", (), {})

    def wait(self, n):
        """Hold still for n control steps (1 step = 0.04 s), n <= 400."""
        return self._call("wait", (n,), {})

    def find(self, cam="wrist", text=None, *, at=None, points=None, labels=None, box=None):
        """Outline objects in the single wrist camera picture with SAM3 (cam=wrist)."""
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels, box=box))

    def measure(self, target, *, cams="auto"):
        """Measure an object in 3-D from the wrist camera RGB-D picture."""
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Back-project pixel ``xy`` of camera ``cam`` (wrist) to 3-D world coordinates."""
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="wrist"):
        """Project 3-D world point ``xyz`` into wrist camera pixel (x, y)."""
        return self._call("to_pixel", (xyz, cam), {})

    @property
    def task(self):
        return self._call("task", (), {})

    def state(self):
        return self._call("state", (), {})

    def image(self, cam="wrist"):
        return self._call("image", (cam,), {})

    def depth(self, cam="wrist"):
        return self._call("depth", (cam,), {})

    def look(self, cams="wrist", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        """Attach the current wrist camera picture to this cell result."""
        return self._call("look", (cams,), dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom,
                                                tile=tile, note=note))

    def camera(self, cam="wrist"):
        return self._call("camera", (cam,), {})

    @property
    def things(self):
        return self._call("things", (), {})

    def __repr__(self) -> str:
        return ("robot (single wrist cam): goto, arc, gripper, home, wait | find, measure, to_world, to_pixel | "
                "task, state, image, depth, look, camera, things")
