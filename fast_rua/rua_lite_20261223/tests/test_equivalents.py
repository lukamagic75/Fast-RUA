"""Thirteen synthetic controls, explicitly separate from missing archive replays.

No artificial files are passed to _pinned, and no case below proves that the
Windows images, bus samples or controller outputs match a historical capture.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
from typing import Any
import unittest
from unittest.mock import Mock, patch

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from offline_support import AGV, B, BLOCKED, CFG, KEYS, R, VIEWS, Rotation, np
from check_fk import Scene
from test_lite import FAR_START, NEAR_START, REFERENCE, Rig
from mac_regression import HISTORICAL

# Fixed independent calibration inputs for synthetic forward projection.
OFFSETS = {
    "p1": (-14.215230750581227,-8.39004674436904,157.4470945158363),
    "p2": (6.119747,-23.480955,170.801371),
    "p3": (-20.1231716394,-9.9170092938,157.7795906465),
    "p4": (-34.617,5.038,152.539),
}
DEPTH = {"p1":.260,"p2":.296,"p3":.338,"p4":.315}
P2_PREVIOUS = (6.371,-15.343,170.627)
HISTORY_REFERENCE = [78.45667266845703,-337.415313720703,509.2537231445312,
                     179.4127655029297,-1.39302396774292,-78.14076232910156]
Vec = list[float]


def _mock_surface(taught: Vec, task: str, offset: tuple[float,...],
                  shift: tuple[float,...], depth: float) -> np.ndarray:
    """Project a known synthetic surface and use the candidate's real mask/depth code."""
    k = np.array([[600.,0,320.],[0,597.,240.],[0,0,1.]])
    rgb = np.full((480,640,3),85,dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2],bool)
    # A 200 x 160 contour has an exactly representable OpenCV center.
    mask[161:322,222:423] = True
    mask[177:185,290:315] = False
    z = np.zeros(mask.shape)
    z[mask] = depth
    z[232,316] = .369
    z[238,321] = 0.
    # Known mask center (322,241). Generate the camera pose from an independent
    # rotation calculation, not from the candidate's recovered grasp.
    p_cam = np.array([2/600,1/597,1.])*depth*1000
    orientation = Rotation.from_euler("xyz",taught[3:],degrees=True)
    wanted = np.asarray(taught[:3]) + orientation.apply(offset) + np.asarray(shift)
    ext = np.array(CFG["camera_in_tool_m"])
    ext[:3,3] *= 1000.
    tcp = np.eye(4)
    tcp[:3,:3] = np.diag([1.,-1.,-1.])
    tcp[:3,3] = wanted - tcp[:3,:3]@(ext[:3,:3]@p_cam+ext[:3,3])
    pose = B.transform_pose(tcp)
    snap = dict(tcp=pose,joint=[0.]*6)
    messages = []
    def remote(kind: str, payload: dict[str,Any]) -> Any:
        messages.append(kind)
        if kind=="find":
            return [327,243]
        if kind=="image":
            return dict(image_id=hashlib.sha256(b"480x640:"+rgb.tobytes()).hexdigest())
        assert kind=="segment" and payload["points"]==[[327,243]]
        return dict(masks=["synthetic"])
    vision = NS(close=lambda *_:True,grid=lambda im:im,request=lambda im:dict(messages=[dict(content=[{}])]),
                remote=remote,parse=lambda response:response,b64=lambda _:None,
                decode=lambda data:(b"",mask),write=Mock(),review=Mock())
    s = NS(b=B,cfg=CFG,check=Mock(),vision=vision,arm=NS(require_idle=lambda:snap))
    with patch.object(R,"_capture",return_value=(rgb,z,k,snap,time.monotonic())):
        recovered = R._surface_once(s,task,snap)
    assert messages==["find","image","segment"]
    assert vision.review.call_args.args[-1]["pixel"]==[322,241]
    np.testing.assert_allclose(recovered,wanted,atol=1e-7,rtol=0)
    return np.asarray(recovered)


class SyntheticSubstitutes(unittest.TestCase):
    """Match the 13 functional questions without claiming a historical replay."""

    @classmethod
    def setUpClass(cls) -> None:
        """Require a one-to-one mapping with all unavailable evidence cases."""
        assert set(unittest.defaultTestLoader.getTestCaseNames(cls)) == set(HISTORICAL)
        cls.scene = Scene()

    @classmethod
    def tearDownClass(cls) -> None:
        """Verify isolation after the geometry and hand-state Mocks."""
        cls.scene.check_unchanged()
        assert not BLOCKED

    def _pose(self, task: str) -> Vec:
        return self.scene.tcp(CFG["operation"][KEYS[REFERENCE[task]]]["pos2"])

    def test_reference(self) -> None:
        """Mock P1 reference recovery, translation covariance and XY/Z rejection."""
        taught = HISTORY_REFERENCE.copy()
        top = _mock_surface(taught,"p1",OFFSETS["p1"],(0.,0.,0.),.258)
        a = R._options([])
        np.testing.assert_allclose(a.offsets["p1"],OFFSETS["p1"],rtol=0,atol=1.e-10)
        for change in ((0.,0.,0.),(1.2,2.3,-3.4)):
            goal = R._grasp_goal(NS(b=B),"p1",taught,top+change,a)
            np.testing.assert_allclose(np.subtract(goal,taught[:3]),change,atol=1.e-8)
        for change in ((121.,0.,0.),(0.,0.,31.)):
            with self.assertRaises(RuntimeError):
                R._grasp_goal(NS(b=B),"p1",taught,top+change,a)

    def test_recorded_depth(self) -> None:
        """Mock same-frame P1 reconstruction, including a missing depth pixel."""
        pose = self._pose("p1")
        shift = (-1.181,.680,-2.546)
        xyz = _mock_surface(pose,"p1",OFFSETS["p1"],shift,DEPTH["p1"])
        result = R._grasp_goal(NS(b=B),"p1",pose,xyz,R._options([]))
        np.testing.assert_allclose(np.subtract(result,pose[:3]),shift,atol=1.e-7)

    def test_return_isolated(self) -> None:
        """Use the available AGV capture and test all permitted and invalid starts."""
        for q,n in ((FAR_START,2),(NEAR_START,1),(AGV,0)):
            mock = Rig(self.scene,["--return-agv"],q).run()
            self.assertEqual(len(mock.route),n)
            self.assertFalse(any(x[0] in ("photo","grip","release","set") for x in mock.events))
        other = Rig(self.scene,["--return-agv"],CFG["operation"][KEYS[5]]["pos2"])
        with self.assertRaisesRegex(RuntimeError,"回位起点"):
            other.run()
        self.assertEqual(other.route,[])

    def test_p3_retraction(self) -> None:
        """Model a P3 top with 2.5 mm lift and check both residual bounds."""
        pose = self._pose("p3")
        xyz = _mock_surface(pose,"p3",OFFSETS["p3"],(0.,0.,2.5),DEPTH["p3"])
        a = R._options(["--only","p3"])
        s = Rig(self.scene).s
        plan = R._place_plan(s,"p3",a.place_offsets["p3"])
        goal = R._grasp_goal(s,"p3",pose,xyz,a)
        np.testing.assert_allclose(np.subtract(goal,pose[:3]),[0,0,2.5],rtol=0,atol=1e-6)
        for z in (-4.99,0.,4.99):
            self.assertAlmostEqual(R._p3_height(s,pose,np.add(goal,[0,0,z]),plan,a),z,places=6)
        for z in (-5.001,5.001):
            with self.assertRaisesRegex(RuntimeError,"抓高残差"):
                R._p3_height(s,pose,np.add(goal,[0,0,z]),plan,a)

    def test_real_top_history(self) -> None:
        """Mock repeated top measurements for all four stations with known translations."""
        for task in OFFSETS:
            measurements = []
            pose = self._pose(task)
            translations = [(0.,0.,0.),(4.77,0.,0.),(5.74,0.,0.)] if task=="p3" else [
                (0.,0.,0.),(-1.92049,5.148,.27659)]
            for shift in translations:
                measurements.append(_mock_surface(pose,task,OFFSETS[task],shift,DEPTH[task]))
            np.testing.assert_allclose(np.diff(measurements,axis=0),np.diff(translations,axis=0),
                                       atol=1.e-6,rtol=0)

    def test_place_both_directions_1mm(self) -> None:
        """Verify 39 numerical IK solutions on the 35 mm segment and reverse."""
        ref = CFG["operation"][KEYS[5]]["pos2"]
        taught = self.scene.tcp(ref)
        points = {}
        for step in [*range(36),8.75,17.5,26.25]:
            tcp = np.add(taught,[0.,5.45,2.5+step,0.,0.,0.]).tolist()
            q = self.scene.inverse(tcp,ref)
            B.check_joints(q,CFG["limits"])
            self.assertLess(max(abs(x-y) for x,y in zip(q,ref,strict=True)),30.)
            np.testing.assert_allclose(self.scene.tcp(q),tcp,atol=.001,rtol=0)
            points[step] = q
        self.assertEqual(len(points),39)
        for indices in (range(35,-1,-1),range(36)):
            self.assertLess(float(np.max(np.abs(np.diff([points[i] for i in indices],axis=0)))),.73)

    def test_lift(self) -> None:
        """Mock held and near-empty 0x281 tuples, including the threshold edges."""
        for pairs, warning in ((((244,192),(248,0),(188,198)),False),
                               (((234,0),(235,20),(245,0)),False),
                               (((250,-21),(245,20),(247,0)),False),
                               (((235,20),(235,-20),(235,0)),True),
                               (((243,0),(253,0),(249,0)),True)):
            values = [(p,0,c,29,0) for p,c in pairs]
            state = NS(check=Mock(),trace=NS(since=lambda t:[True],current=lambda:values))
            if warning:
                with self.assertLogs("rua",level="WARNING") as capture:
                    R._check_lift(state)
                self.assertIn("疑似空夹"," ".join(capture.output))
            else:
                with self.assertNoLogs("rua",level="WARNING"):
                    R._check_lift(state)

    def test_actual_p2_preview_1912(self) -> None:
        """Replay the earlier P2 calibration in a synthetic 299 mm observation."""
        pose = self._pose("p2")
        top = _mock_surface(pose,"p2",P2_PREVIOUS,(0.,0.,0.),.299)
        a = R._options(["--only","p2","--preview-only","--offset-p2=6.371,-15.343,170.627"])
        result = R._grasp_goal(NS(b=B),"p2",pose,top,a)
        np.testing.assert_allclose(result,pose[:3],atol=1.e-7,rtol=0)
        preview = Rig(self.scene,["--only","p2","--preview-only"]).run()
        self.assertFalse(any(e[0] in ("set","grip","release") for e in preview.events))

    def test_current_after_recenter(self) -> None:
        """Check current P2 offset with a synthetic 296 mm observation and live XYZ delta."""
        pose = self._pose("p2")
        top = _mock_surface(pose,"p2",OFFSETS["p2"],(0.,0.,0.),.296)
        args = R._options([])
        for delta in ((0.,0.,0.),(1.,2.,-3.)):
            now = R._grasp_goal(NS(b=B),"p2",pose,top+delta,args)
            np.testing.assert_allclose(np.subtract(now,pose[:3]),delta,rtol=0,atol=1e-7)
        self.assertEqual(args.offsets["p2"],OFFSETS["p2"])
        self.assertEqual(args.place_offsets["p3"],(0.,5.45,2.5))

    def test_p4_image_crosscheck(self) -> None:
        """Use two controlled P4 centers to verify horizontal registration."""
        pose = self._pose("p4")
        measurements = [_mock_surface(pose,"p4",OFFSETS["p4"],delta,.315)
                        for delta in ((0.,0.,0.),(-1.87,5.45,0.))]
        np.testing.assert_allclose(measurements[1]-measurements[0],[-1.87,5.45,0.],rtol=0,atol=1.e-6)
        self.assertEqual(tuple(R.TOOL_GRIP_OFFSET_MM["p4"]),OFFSETS["p4"])

    def test_mask_1845_rejected(self) -> None:
        """Use a synthetic connected tray touching 194 right and 66 bottom pixels."""
        mask = np.zeros((480,640),bool)
        mask[230:466,399:638] = True
        mask[266:460,630:640] = True
        mask[465:480,486:552] = True
        self.assertEqual((mask[:,-1].sum(),mask[-1,:].sum()),(194,66))
        with self.assertRaisesRegex(RuntimeError,"截断"):
            R._body_center(mask,[450,280],"p2")

    def test_real_place_replay(self) -> None:
        """Run the actual preflight planner with numerical FK/IK and no devices."""
        rig = Rig(self.scene)
        plans = R._preflight(rig.s,tuple(R.TASKS),VIEWS,rig.args)
        self.assertEqual(rig.ops,[])
        self.assertEqual(plans["p2"].pre.q,list(R.TRAY_PRE_Q))
        self.assertEqual(plans["p2"].lift.q,list(R.TRAY_LIFT_Q))
        self.assertGreater(self.scene.tcp(VIEWS[KEYS[2]])[2],600.)
        p = plans["p3"]
        self.assertAlmostEqual(p.lower.tcp[2],408.670928955078,delta=.1)
        np.testing.assert_allclose(np.subtract(p.above.tcp,p.lower.tcp),[0,0,35,0,0,0],atol=.00001)

    def test_p2_interpolation(self) -> None:
        """Resample the original four P2 transfer segments at 1001 points each."""
        bridge = CFG["operation"][KEYS[3]]["pos1"]
        lower = list(R.TRAY_POS2_Q)
        p0,r0 = self.scene.pose(lower)
        points = [bridge,list(R.TRAY_PRE_Q),lower,list(R.TRAY_LIFT_Q),bridge]
        for idx,(a,b) in enumerate(zip(points[:-1],points[1:],strict=True)):
            q = np.linspace(a,b,1001)
            self.assertTrue(np.all((q>=self.scene.lo)&(q<=self.scene.hi)))
            p,r = (np.stack(x) for x in zip(*(self.scene.pose(row) for row in q),strict=True))
            direction = -1 if idx<2 else 1
            self.assertTrue(np.all(direction*np.diff(p[:,2])>0))
            for y in (-25.,0.,25.):
                tip = np.array([0.,y,220.])
                delta = p+r@tip-(p0+r0@tip)
                z = delta[:,2]
                self.assertTrue(np.all(direction*np.diff(z)>0))
                if idx in (1,2):
                    self.assertLess(np.linalg.norm(delta[z<=38,:2],axis=1).max(),.8)
                elif idx==0:
                    self.assertGreater(z.min(),40.8)
                else:
                    self.assertGreater(z.min(),83.4)


if __name__=="__main__":
    unittest.main(verbosity=2)
