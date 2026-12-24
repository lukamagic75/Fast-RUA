"""Host side of robot.* for FR3C + DexHand021 S (single wrist camera ONLY)."""

from __future__ import annotations

from ..armhost import ARM_CALLS, ArmHost, camera_checker

PUBLIC = ARM_CALLS
CAMS = ("wrist",)
ALIASES = {
    "eye_in_hand": "wrist",
    "robot0_eye_in_hand": "wrist",
    "hand": "wrist",
    "d435i": "wrist",
    "wrist_rgb": "wrist",
}
check_cam = camera_checker(CAMS, ALIASES)
FINGER_STROKE_M = 0.08


class MuQHost(ArmHost):
    public = PUBLIC
    cams = CAMS
    aliases = ALIASES
    finger_stroke_m = FINGER_STROKE_M
    step_s = 0.04
    unreachable_note = ("the FR3C arm cannot reach that pose cleanly; near outer stations (|x| > 0.30 m: AGV "
                        "or conveyor), pitch=90 fails if z is slightly too high (e.g. > 0.330 m at x>=0.355 over AGV "
                        "or > 0.315 m over conveyor) — lower grasp z by 3-5 mm (use z=0.328..0.330 over AGV, NOT 0.326 or lower) "
                        "or pull 5-15 mm inward toward x=0 (-dx on AGV, +dx on conveyor), and verify with dry_run=True")
    stalled_advice = "try another pitch or approach from directly above"
    stretched_advice = "aim at a point nearer the arm base"
    jammed_advice = "move clear above the obstacle before approaching"
