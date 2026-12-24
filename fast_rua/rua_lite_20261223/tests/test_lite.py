"""Local regression for order, exact command contents, defaults, and cancellation."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr
import copy
import hashlib
import io
import logging
import math
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace as NS
from typing import Any
import unittest
from unittest.mock import Mock, patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_support import (AGV, B, BLOCKED, CFG, KEYS, R, ROOT, SEALED_SHA, VIEWS,
                             archive_source, np)
from check_fk import Scene

Vec = list[float]
LOG = logging.getLogger("lite")
# Published 19:50 visual deltas in mm, only to exercise dynamic pre-grasp planning.
DELTAS = {"p1": (-1.181,.680,-2.546), "p2": (1.804,-1.318,.690),
          "p3": (1.052,1.494,2.684), "p4": (-1.562,9.730,1.563)}
REFERENCE = {"p1": 0, "p2": 2, "p3": 1, "p4": 5}
FAR_START = CFG["operation"][KEYS[7]]["pos1"]
NEAR_START = CFG["initial_pose"]
LEGACY_EXTRA = {4, 8, 9, 14, 24, 28}
# The ordered list is deliberately independent of _pair, _place and label classification.
BASE = [
    (0,"observation"), (0,"pos1_shifted"), (0,"ik_grasp"), (0,"pos1_shifted"), (0,"pos1"),
    (1,"pos1"), (1,"pos2"), (1,"pos1"), (-1,"pos1"), (-1,"pos2"),
    (2,"observation"), (2,"pos1_shifted"), (2,"ik_grasp"), (2,"pos1_shifted"), (2,"pos1"),
    (3,"pos1"), (3,"q_pre"), (3,"pos2"), (3,"q_lift"), (3,"pos1"),
    (4,"observation"), (4,"pos1"), (4,"ik_grasp"), (4,"pos1"), (5,"pos1"),
    (5,"pos2_above"), (5,"pos2_place"), (5,"pos2_above"), (5,"pos3"),
    (6,"observation"), (6,"pos1"), (6,"ik_grasp"), (6,"pos3"), (7,"pos1"), (7,"pos2"), (7,"pos1"),
]
FULL = [("MoveL" if i in (26,27) else "MoveJ",
         ("RECENTER" if k < 0 else KEYS[k])+"."+p) for i,(k,p) in enumerate(BASE)]
SHORT = [entry for i, entry in enumerate(FULL) if i not in LEGACY_EXTRA]


def _sealed() -> ModuleType:
    data = archive_source("run_rua_p1_p4.py")
    assert hashlib.sha256(data).hexdigest() == SEALED_SHA
    module_name = "_sealed_offline_baseline"
    result = ModuleType(module_name)
    result.__file__ = str(ROOT / "run_rua_p1_p4.py")
    sys.modules[module_name] = result
    exec(compile(data, "<authenticated-sealed-script>", "exec"), result.__dict__)
    return result


class Rig:
    """Only the process boundaries are mocked. The B move functions run unchanged."""

    def __init__(self, scene: Scene, args: list[str] | None = None, start: Vec = NEAR_START,
                 runner: ModuleType = R) -> None:
        self.scene = scene
        self.r = runner
        self.args = runner._options(args or [])
        self.cfg = copy.deepcopy(CFG)
        self.cfg["motion"].update(joint_speed_percent=self.args.speed,
                                  linear_speed_percent=self.args.speed, settle_s=.5)
        self.q = list(start)
        self.ops: list[dict[str, Any]] = []
        self.events: list[tuple[Any, ...]] = []
        self.errors: list[str] = []
        self.preview = False
        self.drop_shifts: set[int] = set()
        self.fail_at = ""
        self.deltas = dict(DELTAS)
        self.hall = 250
        self.tip = scene.tcp(self.q)
        self.samples = 0
        # No transports, receivers, CAN, camera, lock or SDK are created.
        with patch.object(runner.xmlrpc.client, "ServerProxy", return_value=self):
            self.s = runner._Station(B, self.cfg, ROOT)
        self.s.arm.state = self._feedback
        self.s.connect = self._connect
        self.s.stop = self.errors.append
        self.s.fingers = self._finger
        self.s.hand = NS(set_grip_hall_value=self._set_hall)
        self.s.trace = NS(since=self._lift, current=lambda: [(240,0,180)]*3, fault="")
        self.vision = NS(__file__=str(ROOT / "rua_direct_006.py"), DIR=ROOT,
                         pre=lambda: self.events.append(("pre",)),
                         dp=NS(delta=lambda a, b: float(np.max(np.abs(np.subtract(a,b))))),
                         close=lambda a,b,*tol: math.dist(a,b)<.2)

    def _feedback(self) -> dict[str, Any]:
        self.samples += 1
        return dict(tcp=self.tip.copy(), joint=self.q.copy(), done=1, speed=[0.]*6)

    def _set_hall(self, n: int) -> bool:
        self.hall = n
        self.events.append(("set", n))
        return True

    def _connect(self, stack: ExitStack, *, preview: bool) -> None:
        self.preview = preview
        self.events.append(("mock_ready", preview))

    def _finger(self, command: str, target: int = 0) -> None:
        if self.preview:
            raise AssertionError("Hand call during preview")
        self.events.append((command, self.s.audit_label, target))

    def _lift(self, stamp: int) -> list[bool]:
        self.events.append(("check_lift", self.s.audit_label))
        return [True]

    def _sleep(self, duration: float) -> None:
        self.events.append(("settle", self.s.audit_label, duration))
        if self.ops:
            op = self.ops[-1]
            assert "settle" not in op
            op.update(settle=duration, feedback_before_settle=self.samples-op["samples"])

    def _surface(self, station: Any, task: str, obs: dict[str, Any]) -> Vec:
        self.events.append(("photo",task,station.audit_label))
        station.frame_stamp = time.monotonic()
        ref = self.cfg["operation"][KEYS[REFERENCE[task]]]["pos2"]
        xyz, rot = self.scene.pose(ref)
        return (xyz + self.deltas[task] + rot @ self.args.offsets[task]).tolist()

    def _move(self, kind: str, q: Vec, tcp: Vec, args: tuple[Any, ...]) -> int:
        name = self.s.audit_label
        if name == self.fail_at:
            raise OSError("injected transport failure")
        if self.preview and name != "initial_pose" and not name.endswith(".observation"):
            raise AssertionError("Unexpected descent")
        B.check_joints(q, self.cfg["limits"])
        np.testing.assert_allclose(self.scene.tcp(q), tcp, atol=1e-5, rtol=0)
        self.q, self.tip = list(q), list(tcp)
        self.ops.append(dict(kind=kind, name=name, q=list(q), tcp=list(tcp), args=args, samples=self.samples))
        self.events.append((kind, name))
        return 0

    def GetForwardKin(self, q: Vec) -> Vec:
        """Return local FK in the controller's flat format."""
        return [0, *self.scene.tcp(q)]

    def GetInverseKinRef(self, mode: int, tcp: Vec, ref: Vec) -> Vec | int:
        """Supply the nearest scene IK branch or explicit optional refusal."""
        assert mode == 0
        if any(ref == CFG["operation"][KEYS[i]]["pos1"] for i in self.drop_shifts):
            return 112
        return [0, *self.scene.inverse(tcp,ref)]

    def MoveJ(self, q: Vec, tcp: Vec, *args: Any) -> int:
        """Record a mock joint command and advance only in-memory feedback."""
        return self._move("MoveJ",q,tcp,args)

    def MoveL(self, q: Vec, tcp: Vec, *args: Any) -> int:
        """Record a mock vertical command and advance only in-memory feedback."""
        return self._move("MoveL",q,tcp,args)

    def run(self) -> Rig:
        """Run the sealed or candidate task loop against in-process doubles."""
        tasks = () if self.args.return_agv else ((self.args.only,) if self.args.only else tuple(self.r.TASKS))
        with patch.dict(sys.modules, {"pyrealsense2":NS(), "rua_direct_006":self.vision,
                                      "Robot":None, "canfdHand":None, "dump_pose":None}), \
             patch.object(self.r, "_surface", self._surface), patch.object(time, "sleep", self._sleep):
            self.r._execute(self.s, tasks, VIEWS, self.args)
        assert not self.errors and not BLOCKED
        return self

    @property
    def route(self) -> list[tuple[str,str]]:
        """Return ordered mock wire operations with source labels."""
        return [(v["kind"],v["name"]) for v in self.ops]


class Routes(unittest.TestCase):
    """Ordered path tests use the original B wait_target and require_idle."""

    @classmethod
    def setUpClass(cls) -> None:
        """Use one read-only MJCF and compute all three reference routes."""
        cls.scene = Scene()
        cls.short = Rig(cls.scene).run()
        cls.large = Rig(cls.scene, start=FAR_START).run()
        cls.legacy = Rig(cls.scene, ["--legacy-path"], FAR_START).run()
        cls.original = Rig(cls.scene, start=FAR_START, runner=_sealed()).run()

    def test_exact_short_path(self) -> None:
        """Compare every label and command type at the near start."""
        self.assertEqual(self.short.route, SHORT)
        self.assertEqual([sum(a==op for a,_ in self.short.route) for op in ("MoveJ","MoveL")], [28,2])

    def test_initial_pose_only_for_large_start(self) -> None:
        """The long start has exactly one extra transit."""
        self.assertEqual(self.large.route,[("MoveJ","initial_pose")]+SHORT)
        self.assertEqual([sum(a==op for a,_ in self.large.route) for op in ("MoveJ","MoveL")], [29,2])
        self.assertEqual(self.large.ops[0]["q"],CFG["initial_pose"])

    def test_legacy_matches_seal(self) -> None:
        """Check the preserved 35+2 count, labels, targets, order, speed and dwell."""
        self.assertEqual(self.legacy.route,[("MoveJ","initial_pose")]+FULL)
        self.assertEqual([sum(a==op for a,_ in self.legacy.route) for op in ("MoveJ","MoveL")], [35,2])
        self.assertEqual(self.legacy.ops, self.original.ops)
        self.assertEqual(self.legacy.events, self.original.events)
        self.assertEqual({v["settle"] for v in self.legacy.ops},{.5})

    def test_no_extra_legacy_motion(self) -> None:
        """A smaller original start omits initial_pose exactly as in the archive."""
        candidate = Rig(self.scene, ["--legacy-path"]).run()
        self.assertEqual(candidate.ops, Rig(self.scene, runner=_sealed()).run().ops)
        self.assertEqual(candidate.route,FULL)

    def test_exact_six_and_nothing_else(self) -> None:
        """Every retained command equals the original, including dynamically solved targets."""
        kept = [op for i,op in enumerate(self.original.ops[1:]) if i not in LEGACY_EXTRA]
        for actual, original in zip(self.short.ops,kept,strict=True):
            for item in ("kind","name","q","tcp","args"):
                self.assertEqual(actual[item], original[item])
        self.assertEqual(len(self.legacy.ops)-len(self.large.ops),6)

    def test_photo_and_hand_order(self) -> None:
        """Each observation and physical action follows its precise settle."""
        for rig in (self.short,self.large,self.legacy):
            ev = rig.events
            photos = [e for e in ev if e[0]=="photo"]
            self.assertEqual([e[1] for e in photos],list(DELTAS))
            self.assertEqual([e[2] for e in photos],[k+".observation" for k in KEYS[::2]])
            fingers = [e for e in ev if e[0] in {"grip","release"}]
            self.assertEqual([e[0] for e in fingers],["grip","release"]*4)
            self.assertEqual([e[1] for e in fingers],
                [k+(".ik_grasp" if i%2==0 else ".pos2_place" if i==5 else ".pos2")
                 for i,k in enumerate(KEYS)])
            for e in photos+fingers:
                self.assertEqual(ev[ev.index(e)-1 if e[1]!=KEYS[2]+".ik_grasp" else ev.index(e)-2],
                                 ("settle", e[2] if e[0]=="photo" else e[1], .5))

    def test_timing_and_arrival(self) -> None:
        """No sleep can substitute for the two stable feedback samples."""
        for rig, air in ((self.short,18),(self.large,19)):
            self.assertEqual([e["settle"] for e in rig.ops].count(.5),12)
            self.assertEqual([e["settle"] for e in rig.ops].count(.1),air)
            for op in rig.ops:
                self.assertEqual(op["feedback_before_settle"],2)
                self.assertEqual(op["args"][2],15.0)
                self.assertIs(type(op["args"][2]),float)
                dwell = .5 if op["name"].endswith((".observation",".ik_grasp",".pos2",".pos2_place")) else .1
                self.assertEqual(op["settle"],dwell)
            self.assertIs(rig.s.arm.motion,rig.cfg["motion"])
            self.assertEqual(rig.cfg["motion"]["settle_s"],.5)
        self.assertEqual(R._settle_seconds("unknown",False),.5)

    def test_p2_high_bridge_and_lift(self) -> None:
        """Match both pos1 visits and all distinct tray joints."""
        key = KEYS[3]
        tray = [o for o in self.short.ops if o["name"].startswith(key+".")]
        q1 = CFG["operation"][key]["pos1"]
        self.assertEqual([o["q"] for o in tray],[q1,list(R.TRAY_PRE_Q),list(R.TRAY_POS2_Q),list(R.TRAY_LIFT_Q),q1])
        self.assertEqual([e[1] for e in self.short.events if e[0]=="check_lift"],
                         [KEYS[0]+".pos1_shifted", KEYS[2]+".pos1_shifted", KEYS[4]+".pos1", KEYS[6]+".pos3"])

    def test_unshifted_fallback_never_skips_retreat(self) -> None:
        """A missing optional IK keeps the one essential ascent on both routes."""
        for opts in ([],["--legacy-path"]):
            rig = Rig(self.scene,opts)
            rig.drop_shifts = {0,2}
            rig.run()
            for k in (KEYS[0],KEYS[2]):
                idx = rig.route.index(("MoveJ",k+".ik_grasp"))
                self.assertEqual([rig.route[j][1] for j in (idx-1,idx+1)],[k+".pos1"]*2)
                self.assertEqual(rig.route.count(("MoveJ",k+".pos1")),2)
                self.assertIn(("check_lift",k+".pos1"),rig.events)

    def test_p3_vertical_and_height_filter(self) -> None:
        """Keep the bidirectional 35 mm line and reject P3 height drift before pickup."""
        lines = [op for op in self.short.ops if op["kind"]=="MoveL"]
        low, high = (op["tcp"] for op in lines)
        np.testing.assert_allclose(np.subtract(high,low),[0,0,35,0,0,0],atol=1e-8)
        self.assertEqual(self.short.route[self.short.route.index(("MoveL",KEYS[5]+".pos2_above"))+1],
                         ("MoveJ",KEYS[6]+".observation"))
        bad = Rig(self.scene,["--only","p3"])
        bad.deltas["p3"] = (0,0,7.501)
        with self.assertRaisesRegex(RuntimeError, "抓高残差"):
            bad.run()
        self.assertFalse(any(e[0]=="grip" for e in bad.events))
        self.assertEqual(len(bad.errors),1)

    def test_only_exits(self) -> None:
        """No synthetic cross-task motion is added to a single-stage run."""
        for task,last in zip(DELTAS,[KEYS[1]+".pos1",KEYS[3]+".pos1",
                                      KEYS[5]+".pos3",KEYS[7]+".pos1"],strict=True):
            rig = Rig(self.scene,["--only",task]).run()
            self.assertEqual(rig.route[-1][1],last)
            self.assertEqual([e[1] for e in rig.events if e[0]=="photo"],[task])

    def test_p3_exit_depends_on_following_p4(self) -> None:
        """Only a full compact run may fly directly from the lift into P4."""
        entry = ("MoveJ", KEYS[5]+".pos1")
        lift = ("MoveL", KEYS[5]+".pos2_above")
        retreat = ("MoveJ", KEYS[5]+".pos3")
        observe = ("MoveJ", KEYS[6]+".observation")
        for rig, expected_j in ((self.short,28),(self.large,29)):
            self.assertEqual([sum(op==name for op,_ in rig.route) for name in ("MoveJ","MoveL")],
                             [expected_j,2])
            self.assertNotIn(entry,rig.route)
            self.assertNotIn(retreat,rig.route)
            self.assertEqual(rig.route[rig.route.index(lift)+1],observe)
        single = Rig(self.scene,["--only","p3"]).run()
        self.assertNotIn(entry,single.route)
        self.assertNotIn(observe,single.route)
        self.assertEqual(single.route[-3:],[("MoveL",KEYS[5]+".pos2_place"),lift,retreat])
        self.assertEqual(single.ops[-1]["q"],CFG["operation"][KEYS[5]]["pos3"])
        self.assertAlmostEqual(single.ops[-1]["tcp"][2],527.2,delta=.1)
        self.assertEqual(single.ops[-1]["settle"],.1)
        self.assertEqual(single.ops[-1]["feedback_before_settle"],2)
        for start in (NEAR_START,FAR_START):
            old = Rig(self.scene,["--only","p3"],start,runner=_sealed()).run()
            legacy = Rig(self.scene,["--only","p3","--legacy-path"],start).run()
            self.assertEqual(legacy.ops,old.ops)
            self.assertEqual(legacy.events,old.events)
            self.assertIn(entry,legacy.route)
            self.assertEqual(legacy.route[-2:],[lift,retreat])

    def test_observation_already_reached(self) -> None:
        """Skip redundant motion while still settling before the first photo."""
        rig = Rig(self.scene,["--only","p1","--preview-only"],start=AGV).run()
        self.assertEqual(rig.route,[])
        self.assertEqual([e[2] for e in rig.events if e[0]=="settle"],[.5])
        self.assertEqual(sum(e[0]=="photo" for e in rig.events),1)

    def test_abort_restores_motion(self) -> None:
        """A failed transit restores the shared configuration and never releases."""
        rig = Rig(self.scene,["--only","p1"])
        rig.fail_at = KEYS[1]+".pos1"
        with self.assertRaises(B.TransferError):
            rig.run()
        self.assertIs(rig.s.arm.motion,rig.cfg["motion"])
        self.assertEqual(rig.cfg["motion"]["settle_s"],.5)
        self.assertTrue(rig.errors)
        self.assertFalse(any(e[0]=="release" for e in rig.events))

    def test_return_agv_preserved(self) -> None:
        """Check the independent no-hand return at its original timing."""
        rig = Rig(self.scene,["--return-agv"],FAR_START).run()
        self.assertEqual(rig.route,[("MoveJ","initial_pose"),("MoveJ","AGV.observation")])
        self.assertEqual([op["settle"] for op in rig.ops],[.5,.5])
        self.assertFalse(any(e[0] in {"photo","grip","release"} for e in rig.events))

    def test_return_agv_cli_exclusive(self) -> None:
        """Reject path and explicit warmup options, including explicit defaults."""
        for cli in (["--return-agv","--legacy-path"],["--return-agv","--warmup-frames","10"],
                    ["--warmup-frames=15","--return-agv"],["--return-agv","--warmup-frames","7"],
                    ["--speed","15","--legacy-path","--return-agv"]):
            with self.subTest(argv=cli):
                error = io.StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit) as exit_info:
                    R._options(cli)
                self.assertEqual(exit_info.exception.code,2)
                self.assertIn("--return-agv 只能单独使用或与 --speed 同用",error.getvalue())
        for cli, speed in ((["--return-agv"],15.),(["--return-agv","--speed","15"],15.),
                           (["--speed=10","--return-agv"],10.)):
            args = R._options(cli)
            self.assertTrue(args.return_agv)
            self.assertEqual(args.speed,speed)
            self.assertFalse(args.legacy_path)

    def test_one_confirmation_and_cancel(self) -> None:
        """Exercise only the foreground prompt with setup, station and executor mocked."""
        for opts, reply, code in (([],"",0),(["--legacy-path"],"",0),([],"cancel",130)):
            ready = Mock(return_value=reply)
            stub = Mock()
            with tempfile.TemporaryDirectory() as path, ExitStack() as stack:
                stack.enter_context(patch.object(R,"ROOT",Path(path)))
                stack.enter_context(patch.object(R,"_setup",return_value=(B,copy.deepcopy(CFG),VIEWS)))
                stack.enter_context(patch.object(R,"_Station",return_value=stub))
                stack.enter_context(patch.object(logging,"basicConfig"))
                stack.enter_context(patch.object(logging,"FileHandler"))
                stack.enter_context(patch("builtins.input",ready))
                stack.enter_context(patch.dict(sys.modules,{"msvcrt":NS(kbhit=lambda:False)}))
                run = stack.enter_context(patch.object(R,"_execute"))
                self.assertEqual(R.main(opts),code)
                ready.assert_called_once_with("就绪，请手握急停并按 Enter 开始执行（Ctrl+C 取消）")
                if code:
                    run.assert_not_called()
                else:
                    run.assert_called_once()
                    self.assertEqual(run.call_args.args[1],("p1","p2","p3","p4"))
                    self.assertEqual(run.call_args.args[-1].legacy_path, bool(opts))

    def test_speed_and_preview_isolation(self) -> None:
        """Both timing profiles preserve speed bounds and preview-only behavior."""
        for options in ([],["--legacy-path"]):
            rig = Rig(self.scene,options+["--only","p3","--preview-only","--speed","10"]).run()
            self.assertEqual(rig.route,[("MoveJ",KEYS[4]+".observation")])
            self.assertEqual(rig.ops[0]["args"][2],10.)
            self.assertEqual(rig.ops[0]["settle"],.5)
            self.assertFalse([e for e in rig.events if e[0] in ("grip","release","set")])
            self.assertEqual(rig.s.warmup_frames,30 if options else 15)

    def test_p3_ascent_end_verification(self) -> None:
        """A failed upward endpoint must not lead into the next observation."""
        rig = Rig(self.scene)
        prior = rig.s._verify_endpoint
        def verify(expected: Any) -> None:
            prior(expected)
            if rig.ops and rig.ops[-1]["kind"]=="MoveL" and rig.ops[-1]["name"].endswith(".pos2_above"):
                raise RuntimeError("injected upward endpoint failure")
        rig.s._verify_endpoint = verify
        with self.assertRaisesRegex(RuntimeError,"upward endpoint"):
            rig.run()
        self.assertEqual(rig.route[-1],("MoveL",KEYS[5]+".pos2_above"))
        self.assertEqual(len(rig.errors),1)
        self.assertEqual(sum(e[0]=="release" for e in rig.events),3)
        self.assertNotIn(("MoveJ",KEYS[6]+".observation"),rig.route)

    def test_scene_unchanged(self) -> None:
        """Confirm no simulated time, I/O or field driver was used."""
        self.scene.check_unchanged()
        self.assertEqual(BLOCKED,[])


if __name__ == "__main__":
    unittest.main(verbosity=2)
