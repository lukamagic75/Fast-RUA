"""Frozen-scene kinematics. No controller data generation or physics integration."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_support import (AGV, B, BLOCKED, CAPTURE, CFG, DESIGN, KEYS, PINS, R,
                             SCENE, VIEW_SOURCE, VIEWS, Rotation, checked, least_squares, mj, np)

LOG = logging.getLogger("fk")
SAMPLES = 4001
ACCURACY_MM = 1e-5
ROTATION_MM = 150.
TOL_MM = 1.e-7
TIP_MM = 220.
DEG_EPS = 1e-8
Vec = list[float]


class Scene:
    """Base-frame tool kinematics for the unchanged FR3C MJCF."""

    def __init__(self) -> None:
        checked(SCENE)
        self.model = mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(self.model)
        names = [f"j{n}" for n in range(1, 7)]
        self.ids = [int(self.model.joint(n).qposadr[0]) for n in names]
        assert len(set(self.ids)) == 6
        self.arm = self.data.body("wrist3_Link")
        self.base = self.data.body("base_link")
        self.limits = np.asarray(DESIGN["limits"]["joint_deg"], dtype=float)
        self.scene_limits = np.rad2deg(np.asarray([self.model.joint(n).range for n in names]))
        self.lo = np.maximum(self.limits[:, 0], self.scene_limits[:, 0])
        self.hi = np.minimum(self.limits[:, 1], self.scene_limits[:, 1])
        self.data.qpos[self.ids] = np.deg2rad(AGV)
        mj.mj_fwdKinematics(self.model, self.data)
        np.testing.assert_allclose(self.arm.xpos, self.data.site("tool_mount_reference").xpos,
                                   atol=1e-12, rtol=0)
        self.base_r = self.base.xmat.reshape(3, 3).T.copy()
        self.base_o = self.base.xpos.copy()
        self.initial = self.data.qpos.copy()

    def pose(self, q: Vec | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute tool origin in mm and rotation in the robot base frame."""
        self.data.qpos[self.ids] = np.deg2rad(q)
        mj.mj_kinematics(self.model, self.data)
        return (self.base_r @ (self.arm.xpos-self.base_o) * 1000,
                self.base_r @ self.arm.xmat.reshape(3, 3))

    def tcp(self, q: Vec) -> Vec:
        """Return Tool0 as millimetres and fixed XYZ RPY in degrees."""
        p, r = self.pose(q)
        return [*p.tolist(), *Rotation.from_matrix(r).as_euler("xyz", degrees=True).tolist()]

    def inverse(self, target: Vec, ref: Vec) -> Vec:
        """Find a local IK solution on the taught branch using only scene FK."""
        wanted = B.pose_matrix(target)
        def difference(q: np.ndarray) -> np.ndarray:
            p, r = self.pose(q)
            rot = Rotation.from_matrix(wanted[:3, :3].T @ r).as_rotvec()
            return np.r_[p-wanted[:3, 3], ROTATION_MM*rot]
        lim = R.MAX_IK_DELTA_DEG
        low = np.maximum(self.lo, np.asarray(ref)-lim)
        high = np.minimum(self.hi, np.asarray(ref)+lim)
        solved = least_squares(difference, ref, bounds=(low, high), max_nfev=220,
                               xtol=1e-13, ftol=1e-13, gtol=1e-13)
        if not solved.success or np.linalg.norm(solved.fun) > ACCURACY_MM:
            raise ValueError(f"Numerical IK failed with residual {np.linalg.norm(solved.fun):.6f}")
        return solved.x.tolist()

    def ik(self, target: Vec, ref: Vec, *, optional: bool = False) -> Vec | None:
        """Adapt only unreachable optional IK samples to the candidate contract."""
        try:
            return self.inverse(target, ref)
        except ValueError:
            if optional:
                return None
            raise

    def check_unchanged(self) -> None:
        """Verify the FK pass never advanced physics or changed other coordinates."""
        mask = np.ones(self.model.nq, dtype=bool)
        mask[self.ids] = False
        assert self.data.time == 0.0
        np.testing.assert_array_equal(self.data.qpos[mask], self.initial[mask])


def _segment(scene: Scene, label: str, start: Vec, end: Vec,
             writer: Any = None) -> dict[str, Any]:
    q = np.linspace(start, end, SAMPLES)
    xyz = np.empty((SAMPLES, 3))
    tip = np.empty(SAMPLES)
    for i, row in enumerate(q):
        p, rot = scene.pose(row)
        xyz[i] = p
        tip[i] = p[2] + TIP_MM*rot[2, 2]
    margins = {}
    for name, bounds in (("recipe",scene.limits), ("scene",scene.scene_limits)):
        margin = np.minimum(q-bounds[:, 0], bounds[:, 1]-q)
        margins[name] = dict(min_deg=float(margin.min()), out=int(np.sum((margin < -DEG_EPS).any(axis=1))),
                             axis_min_deg=margin.min(axis=0).tolist())
    z = xyz[:, 2]
    t = np.linspace(0., 1., SAMPLES)
    chord = z[0] + t*(z[-1]-z[0])
    below = max(0., min(z[0], z[-1])-z.min())
    tip_below = max(0., min(tip[0], tip[-1])-tip.min())
    if writer is not None:
        for i, point in enumerate(xyz):
            writer.writerow([label, i, round(float(t[i]), 7), *(f"{v:.9f}" for v in q[i]),
                             *(f"{v:.9f}" for v in point), f"{tip[i]:.9f}", f"{chord[i]:.9f}"])
    return dict(label=label, samples=SAMPLES, q0_deg=start, q1_deg=end,
                start_mm=xyz[0].tolist(), end_mm=xyz[-1].tolist(),
                min_z_mm=float(z.min()), max_z_mm=float(z.max()),
                min_interior_mm=float(z[1:-1].min()), dip_mm=float(below),
                max_below_chord_mm=float(max(0., (chord-z).max())),
                max_above_chord_mm=float(max(0., (z-chord).max())),
                max_dq_per_sample_deg=float(np.max(np.abs(np.diff(q,axis=0)))),
                tip_proxy_min_mm=float(tip.min()), tip_proxy_dip_mm=float(tip_below),
                rising_intervals=int(np.sum(np.diff(z)>TOL_MM)),
                falling_intervals=int(np.sum(np.diff(z)<-TOL_MM)),
                limits=margins, pass_floor=bool(below <= TOL_MM),
                pass_joints=all(v["out"]==0 for v in margins.values()))


def measure(scene: Scene, writer: Any = None) -> dict[str, Any]:
    """Check the three requested MoveJ shortcuts against both limit tables."""
    from types import SimpleNamespace
    op = CFG["operation"]
    placement = R._place_plan(SimpleNamespace(b=B, cfg=CFG, fk=scene.tcp, ik=scene.ik), "p3",
                              R._options([]).place_offsets["p3"])
    above = placement.above.q
    target = placement.above.tcp
    p, r = scene.pose(above)
    expected = B.pose_matrix(target)
    assert abs(placement.above.tcp[2] - placement.lower.tcp[2] - 35.) < ACCURACY_MM
    agv_err = math.dist(scene.tcp(AGV)[:3], CAPTURE["before"]["tl_cur_pos"][:3])
    assert agv_err < .2, f"FK convention mismatch {agv_err}"
    view = VIEWS[KEYS[2]]
    starts = [
        ("CurvPlace.pos1 -> P2_VIEW", op[KEYS[1]]["pos1"], view),
        ("CurvCatch.pos1 -> AssmPlace.pos2_above", op[KEYS[4]]["pos1"], above),
        ("AssmPlace.pos2_above -> Assm_obs", above, VIEWS[KEYS[6]]),
    ]
    sections = [_segment(scene, *seg, writer) for seg in starts]
    view_after = R._p2_view(CAPTURE["after"]["jt_cur_pos"])
    check_after = _segment(scene, "P2_VIEW after capture cross-check", starts[0][1], view_after)
    scene.check_unchanged()
    return dict(scene_sha256=PINS[SCENE], mujoco=mj.__version__, simulated_seconds=scene.data.time,
                tool="wrist3_Link / tool_mount_reference", frame="base_link", view_source=VIEW_SOURCE,
                view_agv_fk_error_mm=agv_err, p2_view_z_mm=scene.tcp(view)[2],
                p2_controller_reference_mm=606.973, p2_difference_mm=scene.tcp(view)[2]-606.973,
                p3_ik="scene FK numerical inverse, taught q reference, no controller calls",
                p3_reference_deg=op[KEYS[5]]["pos2"], above_q_deg=above, above_tcp=target,
                lower_tcp=placement.lower.tcp, p3_lower_difference_mm=placement.lower.tcp[2]-408.670928955078,
                p3_ik_position_error_mm=float(np.linalg.norm(p-expected[:3, 3])),
                p3_ik_rotation_error_deg=math.degrees(Rotation.from_matrix(expected[:3,:3].T@r).magnitude()),
                p3_max_delta_deg=float(np.max(np.abs(np.subtract(above,op[KEYS[5]]["pos2"])))),
                segments=sections, supplemental_after_view=check_after, prohibited_io=list(BLOCKED))


def main() -> None:
    """Write numeric samples and JSON to an explicit offline results directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"FK_SAMPLES.csv").open("w", newline="", encoding="utf8") as out:
        w = csv.writer(out)
        w.writerow(["segment","index","fraction",*[f"j{i}_deg" for i in range(1,7)],
                    "base_x_mm","base_y_mm","tool0_z_mm","axis_ref_220_z_mm","linear_z_mm"])
        report = measure(Scene(), w)
    (folder/"FK_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                        allow_nan=False)+"\n", encoding="utf8")
    for entry in report["segments"]:
        LOG.info("%s z %.6f..%.6f end %.6f dip %.8f chord %.8f limits %s",
                 entry["label"],entry["min_z_mm"],entry["max_z_mm"],entry["end_mm"][2],
                 entry["dip_mm"],entry["max_below_chord_mm"],entry["pass_joints"])
        assert entry["pass_floor"] and entry["pass_joints"]
    assert not BLOCKED


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(message)s")
    main()
