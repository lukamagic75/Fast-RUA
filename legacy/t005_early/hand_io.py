"""T005 DX021S binding. The single receive loop publishes motor snapshots under its lock."""
import struct,time,types
from pathlib import Path
import dump_pose as dp
from dump_pose import require
BASE=Path.home()/"Downloads/smartfab_origin/smartfab/windows_file/SmartFab/webModbus"
PINS={"canfdHand.py":"f7f410e25a0d253daa5b306f71426e668a0757d71fe4378d21e42af0d2da399c",
      "zlgcan/zlgcan_x64/zlgcan.dll":"ba5d526921a2b5c491bb1105ef045763b10d7d4f3780a9dcb7c111bf03cbc71c",
      "zlgcan/zlgcan_x64/kerneldlls/USBCANFD.dll":"219c820ee17523431cc62157340d1002da760ece0ede8835458930526ba5bcc4"}
IDS=(1,2,3)
AGE_NS=150_000_000
def sources():
    out={}
    for name,h in PINS.items():
        p=BASE/name
        require(p.resolve()==p and p.is_file() and not p.is_symlink(),"手驱动路径变化")
        b=p.read_bytes()
        require(dp.digest(b)==h,"手驱动或 DLL 摘要不符")
        if name.endswith('.py'):out[name]=b
    return out["canfdHand.py"]
def classify(pos,holding):
    require(len(pos)==3 and all(type(x) is int for x in pos),"三指反馈不全")
    if holding:return all(80<x<=1000 for x in pos)
    return all(abs(x)<80 for x in pos)
class Telemetry:
    """Only actual motor records advance the per-finger sequence. No timer from tactile frames."""
    def __init__(self):
        self.motors={};self.fault=None;self.seq=0
    def feed(self,ident,data,when):
        if ident==0x600:
            self.fault="手部故障反馈";return
        if ident==0x280:
            require(len(data)>=40,"手部电机帧截断")
            records={i:struct.unpack_from("<i",data,4+(i-1)*12)[0] for i in IDS}
            if len(data)>=52:records[4]=struct.unpack_from("<i",data,40)[0]
        elif ident==0x180:
            require(len(data)>=48,"单指反馈截断")
            fid=struct.unpack_from("<H",data)[0]
            require(1<=fid<=4,"未知电机")
            records={fid:struct.unpack_from("<i",data,8)[0]}
        else:return
        self.seq+=1
        for k,x in records.items():self.motors[k]=(self.seq,when,x)
    def snapshot(self,now):
        require(self.fault is None,"手部报告故障")
        records=[self.motors.get(k) for k in IDS]
        require(all(r and 0<=now-r[1]<=AGE_NS for r in records),"三指数据不全或过期")
        return tuple(records)
def after_all(rows,prior,barrier):
    return len(rows)==len(prior)==3 and all(r[0]>a[0] and r[1]>barrier for r,a in zip(rows,prior))
def driver():
    data=sources()
    mod=types.ModuleType("t005_local_hand")
    mod.__file__=str(BASE/"canfdHand.py")
    exec(compile(data,mod.__file__,"exec"),mod.__dict__)
    class Client(mod.HandClient):
        def __init__(self):
            self.telemetry=Telemetry()
            super().__init__()
        def _handle_feedback_frame(self,frame,frame_kind="UNKNOWN"):
            with self._status_lock:
                if frame.err:
                    self.telemetry.fault="CAN error"
                    return
                if not frame.rtr and not frame.eff:
                    n=frame.len if frame_kind=="CANFD" else frame.can_dlc
                    require(0<=n<=len(frame.data),"CAN 帧长度未知")
                    self.telemetry.feed(frame.can_id-self.sys_id,bytes(frame.data[:n]),time.monotonic_ns())
                super()._handle_feedback_frame(frame,frame_kind)
        def clear_errors(self):raise RuntimeError("本入口禁止清错")
        def reset(self):raise RuntimeError("本入口禁止复位")
        def grip(self):raise RuntimeError("禁止隐式清错")
        def release(self):raise RuntimeError("禁止隐式清错")
    return Client()
class Hand:
    def __init__(self,log):
        self.log=log;self.dev=None;self.holding=False;self.failed=False
    def connect(self):
        require(self.dev is None,"拒绝重新连接")
        self.log("hand_connect_requested",driver=PINS["canfdHand.py"])
        self.dev=driver()
        until=time.monotonic()+1.
        while not self.dev._motion_is_ready() and time.monotonic()<until:time.sleep(.01)
        self.check()
    def snapshot(self):
        d=self.dev
        with d._status_lock:
            require(not self.failed and d._rx_error is None and d._motion_is_ready() and d.recv_thread.is_alive(),"手部未就绪")
            rows=d.telemetry.snapshot(time.monotonic_ns())
            require(all(d.status[i]["position"]==row[2] for i,row in zip(IDS,rows)),"反馈不一致")
            return rows
    def check(self):
        rows=self.snapshot()
        require(classify([r[2] for r in rows],self.holding),"开合状态不符或抓持丢失")
        return rows
    def change(self,arm,holding):
        require(not self.failed and holding!=self.holding and arm.allowed and not arm.stopped,"手部阶段错误")
        label="GRIP" if holding else "OPEN"
        arm.approve("工件对准，三指区域净空，确认夹取" if holding else "已目视确认工件得到稳定承托，确认仅张开三指",label)
        before=self.check()
        target=self.dev.get_grip_hall_value() if holding else 0
        require((holding and target==250) or (not holding and target==0),"手部设定值变化")
        submitted=[]
        try:
            self.log("hand_intent",action=label,before=before)
            arm.still(arm.current)
            for finger in IDS:
                self.snapshot()
                arm.latest()
                require(not arm.stopped and arm.anchor is not None,"机械臂状态异常")
                self.log("finger_attempt",finger=finger,action=label)
                if self.dev._send_control_frame_hall(finger,target,200) is not True:
                    raise RuntimeError("单指提交失败，部分执行可能，禁止自动重发")
                submitted.append(finger)
                if finger!=IDS[-1]:time.sleep(.05)
            sent=time.monotonic_ns()
            self.log("hand_submitted",submitted=submitted,barrier_ns=sent)
            end=time.monotonic()+3.;prev=before;ok=0
            while time.monotonic()<end:
                arm.latest()
                rows=self.snapshot()
                if after_all(rows,prev,sent):
                    prev=rows
                    ok=ok+1 if classify([r[2] for r in rows],holding) else 0
                    if ok>=3:
                        self.holding=holding
                        self.log("hand_new_feedback",action=label,motors=rows)
                        return
                time.sleep(.005)
            raise TimeoutError("三指命令后未取得三轮独立新反馈")
        except BaseException:
            self.failed=True
            self.log("hand_state_unknown",submitted=submitted,action=label)
            raise
    def close(self):
        if self.dev is not None:
            require(self.dev.disconnect() is True,"CAN 通道退出异常")
