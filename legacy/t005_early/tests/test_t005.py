"""T005 isolated tests. No devices, remote connections, real poses, or operator input."""
import contextlib,io,struct,unittest,threading,time,types,os,sys,shlex,socket
from unittest.mock import Mock,patch
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import arm_io as arm, dump_pose as dp, hand_io as h, go_pose as go, vision_link as v
import record_observation as obs, rua_live_p1 as rua, spark_login as login
import numpy as np
from scipy.spatial.transform import Rotation
def config():
    return dict(limits=dict(joint_deg=[[-165.,165.]]*6,max_visual_translation_mm=400,max_visual_rotation_deg=45),
                approach_tool_z_mm=30.,error_offset_mm=[0,0,15],camera_in_tool_m=np.eye(4).tolist())
def frame(i,step=2):
    p=dict(**dict.fromkeys(dp.ZERO,0),**dp.IDLE,frame_cnt=(i*step)&255,jt_cur_pos=[0.]*6,tl_cur_pos=[0.]*6,actual_qd=[0.]*6,robot_mode=1,rbtEnableState=1)
    return dict(sequence=i,receive_call_index=i,connection_id='A',packet=p,metadata=dict(state_profile=dp.PROFILE,layout_sha256=dp.LAYOUT,receive_time=dict(value=i*8000000,unit="ns",clock_id="windows_monotonic_ns")))
def tm():return time.monotonic_ns()
class Offline(unittest.TestCase):
    def setUp(self):
        self.s=arm.Space(config(),[-500,-500,-500,500,500,500],50,10)
    def test_bounds_and_velocity(self):
        for arg in (True,166,float("nan"),-200):
            with self.assertRaises(ValueError):self.s.q([arg]*6)
        with self.assertRaises(ValueError):self.s.tcp([501]*6)
        with self.assertRaises(ValueError):self.s.tcp([0]*6,True)
        for speed in (0,9,16,20,True):
            with self.assertRaises(ValueError):arm.rpc_args("MoveL",[0]*6,[0]*6,speed)
    def test_signatures(self):
        for method,n in [('MoveL',13),('MoveJ',11)]:
            packet=arm.rpc_args(method,[0]*6,[1]*6,10)
            self.assertEqual(len(packet),n)
            self.assertEqual(packet[2:7],(0,0,10.,0.,100.))
            self.assertEqual(packet[-2:],(0,[0.]*6))
        with self.assertRaises(ValueError):arm.rpc_args("RobotEnable",[0]*6,[0]*6,10)
    def test_recovery(self):
        low=[1,2,0,3,4,5]
        self.assertEqual(self.s.lift(low),[1,2,51,3,4,5])
        self.assertIsNone(self.s.lift([60]*6))
        a=Mock(space=self.s,current={"tl_cur_pos":low})
        a.fk.return_value=[65]*6
        a.plan.side_effect=lambda p,n,m,t,**kw:dict(kind=m,end={'tl_cur_pos':t})
        self.assertEqual([p['kind'] for p in go.plan_home(a,[0]*6,None)],["MoveL","MoveJ"])
        a.fk.return_value=low
        with self.assertRaises(ValueError):go.plan_home(a,[0]*6,None)
    def test_heartbeat(self):
        self.assertEqual(obs.progress(frame(127),frame(128)),2)
        self.assertEqual(obs.progress(frame(255,1),frame(256,1)),1)
        for step in (0,3,254):
            with self.assertRaises(ValueError):obs.progress(frame(1,step),frame(2,step))
        x=frame(2);x['metadata']['receive_time']['value']+=70000000
        with self.assertRaises(ValueError):obs.progress(frame(1),x)
        x=frame(2);x["connection_id"]="B"
        with self.assertRaises(ValueError):obs.progress(frame(1),x)
    def test_fault(self):
        with patch("time.monotonic_ns",return_value=8000000):
            for k in [*dp.ZERO,*dp.IDLE,"robot_mode","rbtEnableState"]:
                row=frame(1);row['packet'][k]=7
                with self.assertRaises(ValueError):dp.check(row,True)
    def test_feedback_after_ack(self):
        rows=[frame(i) for i in range(1,4)]
        self.assertTrue(arm.confirm_stop(rows,1))
        self.assertFalse(arm.confirm_stop(rows,8000000))
        rows[-1]["packet"]["mc_queue_len"]=1
        self.assertFalse(arm.confirm_stop(rows,1))
        self.assertFalse(arm.confirm_stop([frame(2)]*3,1))
    def test_cancel_before_write(self):
        d=arm.Dispatch();out=[]
        self.assertFalse(d.seal())
        with self.assertRaises(ValueError):d.write(lambda:None,lambda:out.append("send"))
        self.assertEqual(out,[])
    def test_cancel_inside_validate(self):
        d=arm.Dispatch();out=[]
        with self.assertRaises(ValueError):d.write(d.cancel.set,lambda:out.append("send"))
        self.assertFalse(d.started);self.assertEqual(out,[])
    def test_race(self):
        d=arm.Dispatch();stage=threading.Event();resume=threading.Event();out=[]
        def send():
            stage.set();resume.wait(1.);out.append('end')
        th=threading.Thread(target=lambda:d.write(lambda:None,send))
        th.start();self.assertTrue(stage.wait(1.))
        t=threading.Thread(target=lambda:(d.seal(),out.append("stop")))
        t.start();self.assertTrue(d.cancel.wait(1.));resume.set();t.join(2.);th.join(2.)
        self.assertEqual(out,['end','stop'])
        with self.assertRaises(ValueError):d.write(lambda:None,send)
    def test_pending_stop_unverified(self):
        a=object.__new__(arm.Arm)
        a.stopped=False;a.active=arm.Dispatch();a.active.started=True
        a.sent=True;a.io=None;a.lock=threading.Lock();a.rx=NS(error=None);a.failure=None
        a.history=[frame(i) for i in range(1,4)];a.log=Mock()
        with patch.object(arm,"request",return_value=0) as fn,patch("time.monotonic",side_effect=[0.,.5]),patch("time.monotonic_ns",side_effect=[1,25000000,550000000]),contextlib.redirect_stderr(io.StringIO()):
            a.stop();a.stop()
            self.assertEqual(fn.call_count,1)
            self.assertEqual(fn.call_args.args[1],"StopMotion")
            self.assertTrue(a.log.call_args.kwargs['unresolved'])
            self.assertTrue(a.log.call_args.kwargs['post_stop_idle'])
            self.assertIn("未核实",a.log.call_args.kwargs['result'])
    def test_manual_cancel(self):
        with patch.object(arm,'front'),patch("builtins.input",return_value=""):
            with self.assertRaises(ValueError):arm.yes("test","HOVER")
    def test_partial_send(self):
        hand=h.Hand(Mock());hand.dev=Mock();hand.dev.get_grip_hall_value.return_value=250
        hand.dev._send_control_frame_hall.side_effect=[True,False]
        hand.check=Mock(return_value=[]);hand.snapshot=Mock()
        a=Mock(allowed=True,stopped=False,anchor={})
        with patch("time.sleep"),self.assertRaises(RuntimeError):hand.change(a,True)
        self.assertEqual(hand.dev._send_control_frame_hall.call_count,2)
        self.assertTrue(hand.failed)
        for key in ("clear_errors","reset","grip","release"):getattr(hand.dev,key).assert_not_called()
        with self.assertRaises(ValueError):hand.change(a,True)
    def test_freshness(self):
        f=h.Telemetry();payload=bytes(52)
        f.feed(0x280,payload,10)
        orig=f.snapshot(11)
        f.feed(0x180,b'\1\0'+bytes(46),20)
        f.feed(0x380,bytes(48),21)
        self.assertFalse(h.after_all(f.snapshot(22),orig,15))
        with self.assertRaises(ValueError):f.snapshot(11+h.AGE_NS)
        f.feed(0x280,payload,25)
        self.assertTrue(h.after_all(f.snapshot(26),orig,20))
        self.assertFalse(h.after_all(f.snapshot(26),orig,25))
        f.feed(0x600,b'\0'*6,27)
        with self.assertRaises(ValueError):f.snapshot(28)
    def test_no_overlap(self):
        self.assertFalse(h.classify([80]*3,True));self.assertFalse(h.classify([80]*3,False))
        self.assertFalse(h.classify([250,250,0],True))
        self.assertTrue(h.classify([250]*3,True))
    def test_socket_before_camera(self):
        a=NS()
        with patch.object(v,"modules",return_value=(a,a,a)),patch.object(v,"read_pose",return_value=([],[],"fake")),patch.object(v,"check_ready",side_effect=ValueError("unavailable")),patch.object(v,"color_lock") as camera:
            with self.assertRaises(ValueError):v.observe("",Mock())
            camera.assert_not_called()
    def test_listener(self):
        b=b"000: 2 0 00010000 0001 01 123 @t004.rua.final.1217"
        self.assertTrue(v.listener(b))
        for raw in (b"",b+b"x",b.replace(b"00010000",b"00000000"),b.replace(b"0001 01",b"0001 03")):
            self.assertFalse(v.listener(raw))
    def test_clock(self):
        with self.assertRaises(ValueError):v.fresh({"utc":dp.stamp(),"start_ns":tm()-400_000_000_000})
    @unittest.skipUnless(sys.platform=="win32" and (login.ROOT/"lib/spark.host").is_file(),"Windows SSH installation")
    def test_login_launcher(self):
        self.assertEqual(shlex.split(login.command()[-1])[-1],login.REMOTE)
        with patch.object(sys,'argv',['spark_login.py']),patch('subprocess.call') as call,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(login.main(),0);call.assert_not_called()
    def test_geometry(self):
        r=Rotation.from_matrix(np.array([[0,0,-1],[-1,0,0],[0,1,0]]).T)
        # Synthetic rigid transform, no site parameters.
        a,b=rua.compute([0,0,450,180,0,0],[0.,0.,.25],r,np.zeros(3),config(),self.s,self.s)
        self.assertAlmostEqual(a[2],385.)
        self.assertAlmostEqual(b[2],355.)
        with self.assertRaises(ValueError):rua.compute([0,0,450,180,0,0],[0.,0.,.1],r,np.zeros(3),config(),self.s,self.s)
if __name__=="__main__":unittest.main()
