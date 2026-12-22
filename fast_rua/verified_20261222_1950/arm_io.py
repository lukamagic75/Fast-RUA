"""T005 single operator motion support. Nothing moves during import or inspection."""
from contextlib import contextmanager
import os, sys, time, math, threading, xmlrpc.client, signal
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import dump_pose as dp
from record_observation import progress
from dump_pose import ROOT, require, vec, scalar, delta
P_PIN="5d3829cbff71d9f9ee92243587344788da15171b29ec373b5c90b8cc7905d9f6"
IO_PIN="c55d04d56a4d5ff7d8fea5abaac48d653b3e41564e19d224ccaf51e19740416a"
def recipe():
    c=dp.strict_json(dp.local_file(ROOT/'lib/recipe.json',P_PIN))
    require(c['robot_ip']==dp.HOST and c['tool']==c['user']==0,"配方身份")
    return c
def front():
    require(__debug__ and sys.platform=="win32" and all(s.isatty() for s in (sys.stdin,sys.stdout,sys.stderr)),"仅限 Windows 本机交互终端")
def yes(prompt,token):
    front()
    require(input(prompt+"。仅确认时输入 "+token+" 并回车 > ").strip()==token,"取消")
@contextmanager
def exclusive():
    import msvcrt
    with (ROOT/'active.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        yield
def rotation(t):
    return Rotation.from_euler("xyz",vec(t)[3:],degrees=True)
def angle(a,b):
    return math.degrees((rotation(a).inv()*rotation(b)).magnitude())
def close(a,b,mm=.6,deg=.4):
    return math.dist(vec(a)[:3],vec(b)[:3])<=mm and angle(a,b)<=deg
def read_pose(name):
    p=Path(name)
    if not p.is_absolute():p=ROOT/'poses'/p
    require(p.parent==ROOT/'poses' and p.suffix=='.json',"请选择本机 poses 下的测量记录")
    data=dp.local_file(p);r=dp.strict_json(data)
    require(r["schema"]=="T005_POSE_V1" and r['layout']==dp.LAYOUT and r['host']==dp.HOST and r['profile']==dp.PROFILE and r["stationary_ok"] is True and r["units"]==["deg","mm,deg"],"测姿记录不合格")
    require(all(r['flags'][k]==v for k,v in {**dict.fromkeys(dp.ZERO,0),**dp.IDLE}.items()),"测姿状态")
    return vec(r["jt_cur_pos"]),vec(r["tl_cur_pos"]),dp.digest(data)
class Space:
    def __init__(self,cfg,box,z,speed):
        self.lo=vec(box)[:3]; self.hi=vec(box)[3:]
        require(all(a<b for a,b in zip(self.lo,self.hi)),"TCP 限界顺序无效")
        self.z=scalar(z)
        require(self.lo[2]<self.z<self.hi[2],"净空高度超出 TCP 限界")
        self.limits=[vec(x,2) for x in cfg["limits"]["joint_deg"]]
        require(len(self.limits)==6 and all(a<b for a,b in self.limits),"关节限界")
        self.speed=scalar(speed)
        require(10<=self.speed<=15,"速度只允许 10 到 15%")
    def q(self,q):
        q=vec(q)
        require(all(a<=x<=b for x,(a,b) in zip(q,self.limits)),"越过关节限位")
        return q
    def tcp(self,t,travel=False):
        t=vec(t)
        require(all(a<=x<=b for x,a,b in zip(t[:3],self.lo,self.hi)),"TCP 超出实测边界")
        if travel:require(t[2]>=self.z,"低于平移净空")
        return t
    def lift(self,t):
        t=self.tcp(t)
        if t[2]>=self.z:return None
        out=t[:];out[2]=self.z+1.
        return self.tcp(out,True)
def add_bounds(p):
    p.add_argument("--box",nargs=6,type=float,metavar=("XMIN","YMIN","ZMIN","XMAX","YMAX","ZMAX"),help="基座系实测 TCP 边界 mm")
    p.add_argument("--clearance",type=float,help="基座系实测安全平移最低高度 mm")
    p.add_argument("--speed",type=int,choices=range(10,16),default=10)
def limits(args,cfg):
    require(args.box is not None and args.clearance is not None,"缺本工位实际 --box 和 --clearance，未连接")
    return Space(cfg,args.box,args.clearance,args.speed)
def rpc_args(method,q,t,speed):
    require(method in ("MoveJ","MoveL") and 10<=scalar(speed)<=15,"方法或速度")
    common=(vec(q),vec(t),0,0,float(speed),0.,100.)
    return common+(([0.]*4,-1.,0,[0.]*6) if method=="MoveJ" else (-1.,0,[0.]*4,0,0,[0.]*6))
class Dispatch:
    """The only motion write boundary. A pending connect cannot dispatch after cancellation."""
    def __init__(self):
        self.gate=threading.Lock()
        self.cancel=threading.Event()
        self.started=False
        self.done=threading.Event()
        self.ack=0
        self.error=None
    def write(self,validate,send):
        with self.gate:
            require(not self.cancel.is_set() and not self.started,"发送已取消或已发送")
            validate()
            require(not self.cancel.is_set(),"已停止")
            self.started=True
            send()
    def seal(self):
        self.cancel.set()
        with self.gate:return self.started
def request(io,method,args,dispatch=None,validate=None):
    move=method in ("MoveJ","MoveL")
    require(method in ("MoveJ","MoveL","GetInverseKinRef","GetForwardKin","StopMotion") and (dispatch is not None)==move,"拒绝意外 RPC")
    class Guarded(io["OneShotTransport"]):
        def send_content(self,conn,body):
            if not move:return super().send_content(conn,body)
            conn.connect()
            conn.auto_open=False
            send=super().send_content
            dispatch.write(validate,lambda:send(conn,body))
    transport=Guarded(1.,90. if move else 2.)
    with xmlrpc.client.ServerProxy("http://"+dp.HOST+":20003",transport=transport) as proxy:
        res=getattr(proxy,method)(*args)
    if method.startswith("Get"):return list(io["fk_result"](res))
    require(type(res) is int and res==0,method+" 未明确成功")
    return res
def stationary(p):
    return all(p[k]==v for k,v in dp.IDLE.items()) and max(map(abs,vec(p['actual_qd'])))<=.1

def _check_phase(row: dict, in_flight: bool) -> dict:
    """Validate controller feedback against the local dispatch phase.

    Args:
        row: A timestamped FR3C feedback record.
        in_flight: True only for this process's already dispatched leg.

    Returns:
        The unmodified packet. Arrival requires a separate stationary check.
    """
    if not in_flight:
        return dp.check(row, True, True)
    p = dp.check(row, False, False)
    for name in ("robot_mode", "rbtEnableState"):
        require(type(p[name]) is int and p[name] == 1, "控制模式或使能异常 " + name)
    state = tuple(p[name] for name in ("program_state", "robot_state", "motion_done", "mc_queue_len"))
    require(all(type(v) is int for v in state), "运动反馈类型异常")
    require(state in ((1, 1, 1, 0), (1, 1, 0, 0), (1, 1, 1, 1), (2, 2, 0, 0)),
            "未识别的在途反馈 " + str(state))
    return p

def confirm_stop(rows,after):
    if len(rows)<3:return False
    r=rows[-3:]
    if any(b["metadata"]["receive_time"]["value"]-a["metadata"]["receive_time"]["value"]>60_000_000 for a,b in zip(r,r[1:])):return False
    if not all(a["receive_call_index"]<b["receive_call_index"] and a["metadata"]["receive_time"]["value"]<b["metadata"]["receive_time"]["value"] for a,b in zip(r,r[1:])):return False
    p=r[-1]["packet"]
    return (all(x['metadata']['receive_time']['value']>after and stationary(x['packet']) and
                delta(vec(p['jt_cur_pos']),vec(x['packet']['jt_cur_pos']))<=.05 and
                close(p['tl_cur_pos'],x['packet']['tl_cur_pos']) for x in r)
            and len({x['receive_call_index'] for x in r})==3 and
            all(((b['packet']['frame_cnt']-a['packet']['frame_cnt'])&255) in (1,2) for a,b in zip(r,r[1:])))
class Arm:
    def __init__(self,space,log):
        self.space,self.log=space,log
        self.io=dp.checked_lib("live_io.py",IO_PIN)
        self.rx=dp.receiver()
        self.quit=threading.Event()
        self.failure=None;self.last=None;self.frame=None;self.previous_row=None
        self.guard=lambda:None
        self.active=None;self.sent=False;self.stopped=False;self.allowed=False
        self.thread=threading.Thread(target=self.pump,daemon=True)
        self.threads=[]
        self.anchor=None;self.path=None
        self.history=[]
        self.lock=threading.Lock()
    def _in_flight(self) -> bool:
        """Allow running feedback only after this leg crossed its send boundary."""
        d = self.active
        return bool(self.allowed and not self.stopped and self.sent and self.path is not None
                    and self.anchor is None and d is not None and d.started and not d.cancel.is_set())
    def pump(self):
        try:
            while not self.quit.is_set():
                require(not self.rx.error,"反馈连接断开")
                rows=self.rx.drain_packets();self.rx.drain_chunks()
                if not rows:
                    time.sleep(.003);continue
                for row in rows:
                    p=row["packet"];f=p["frame_cnt"]&255
                    progress(self.previous_row,row)
                    self.previous_row=row
                    self.frame=f
                    with self.lock:
                        self.history=(self.history+[row])[-128:]
                    if not self.stopped:
                        _check_phase(row, self._in_flight())
                        self.space.q(p['jt_cur_pos']);self.space.tcp(p['tl_cur_pos'])
                        a=self.anchor
                        if a is not None:expect(p,a)
                        path=self.path
                        if path is not None:guard_path(path,p)
                    self.last=row
        except BaseException as e:
            self.failure=e
    def latest(self):
        require(not self.stopped,"已停止")
        if self.failure is not None:raise self.failure
        row=self.last
        require(row is not None,"反馈不可用")
        _check_phase(row, self._in_flight())
        return row
    def still(self,expected=None):
        t=time.monotonic()+1.5;seen=-1;good=0
        while time.monotonic()<t:
            if self.last is None and self.failure is None:time.sleep(.004);continue
            row=self.latest()
            if row["receive_call_index"]<=seen:time.sleep(.003);continue
            seen=row["receive_call_index"]
            p=dp.check(row,True,True)
            if expected is None:expected=p
            expect(p,expected);good+=1
            if good>=4:return p
        raise TimeoutError("没有新鲜的静止反馈")
    def __enter__(self):
        try:
            self.rx.start();self.thread.start()
            self.current=self.still();self.anchor=self.current
            require(close(self.fk(self.current['jt_cur_pos']),self.current['tl_cur_pos'],1,1),"FK 与实际 TCP 不一致")
            self.log('initial',q=self.current['jt_cur_pos'],tcp=self.current['tl_cur_pos'],speed=self.space.speed,box=self.space.lo+self.space.hi,clearance=self.space.z)
            return self
        except BaseException:
            self.close();raise
    def close(self):
        self.quit.set()
        if self.thread.is_alive():self.thread.join(1.)
        self.rx.close()
    def __exit__(self,typ,exc,tb):
        try:
            if typ and (self.active or self.sent):self.stop()
        finally:self.close()
    def fk(self,q):
        return self.space.tcp(request(self.io,"GetForwardKin",(self.space.q(q),)))
    def ik(self,t,q0):
        q=self.space.q(request(self.io,"GetInverseKinRef",(0,self.space.tcp(t),self.space.q(q0))))
        require(delta(q,q0)<=8. and close(self.fk(q),t,1.,1.),"逆解跳变或残差过大")
        return q
    def plan(self,start,name,kind,target,travel=False,vertical=False):
        self.latest()
        q0=self.space.q(start['jt_cur_pos']);t0=self.space.tcp(start['tl_cur_pos'],travel)
        if kind=='MoveJ':
            require(travel and not vertical,"关节运动须全程满足净空")
            q=self.space.q(target)
            n=max(1,math.ceil(delta(q,q0)/2.))
            for x in np.linspace(q0,q,n+1)[1:]:
                t=self.space.tcp(self.fk(x.tolist()),True)
        else:
            require(kind=='MoveL',"不支持的运动")
            t=self.space.tcp(target,travel)
            if vertical:require(math.dist(t[:2],t0[:2])<.01 and angle(t,t0)<.01,"抬升必须保持 XY 和姿态")
            n=max(1,math.ceil(math.dist(t[:3],t0[:3])/5.),math.ceil(angle(t0,t)/2))
            r=rotation(t0);v=(r.inv()*rotation(t)).as_rotvec()
            q=q0
            for u in np.linspace(0.,1.,n+1)[1:]:
                rt=r*Rotation.from_rotvec(v*u)
                require(abs(rt.as_matrix()[2,0])<.999999,"欧拉角奇异")
                tp=((1-u)*np.array(t0[:3])+u*np.array(t[:3])).tolist()+rt.as_euler("xyz",degrees=True).tolist()
                q=self.ik(self.space.tcp(tp,travel),q)
        end=dict(jt_cur_pos=q,tl_cur_pos=t)
        item=dict(name=name,kind=kind,start=dict(jt_cur_pos=q0,tl_cur_pos=t0),end=end,travel=travel,vertical=vertical,z=self.space.z)
        self.log("plan",**item)
        print(name,kind,"关节°",np.round(q,3).tolist(),"TCP mm/°",np.round(t,3).tolist())
        return item
    def approve(self,text,token):
        self.still(self.current);self.guard()
        yes(text,token)
        self.still(self.current);self.guard()
        self.log("operator",action=token)
    def run_leg(self,item):
        require(self.allowed and not self.stopped,"尚未许可运动")
        expect(self.current,item['start'])
        self.still(self.current);self.guard()
        kind=item['kind'];end=item['end']
        args=rpc_args(kind,end['jt_cur_pos'],end['tl_cur_pos'],self.space.speed)
        name=item['name']
        self.log("intent",name=name,method=kind,arguments=args)
        d=Dispatch();self.active=d
        def validate():
            self.guard()
            state=dp.check(self.latest(),True,True)
            expect(state,self.current)
            self.path=item
            self.anchor=None
            self.sent=True
        def worker():
            try:
                request(self.io,kind,args,d,validate)
                d.ack=time.monotonic_ns()
            except BaseException as e:d.error=e
            finally:d.done.set()
        th=threading.Thread(target=worker,daemon=True)
        self.threads.append(th)
        th.start()
        deadline=time.monotonic()+90;count=0;last=-1
        while time.monotonic()<deadline:
            row=self.latest();self.guard()
            if d.done.is_set():
                if d.error is not None:raise d.error
                if row["metadata"]["receive_time"]["value"]>d.ack and row["receive_call_index"]>last:
                    last=row["receive_call_index"];p=row["packet"]
                    if stationary(p) and matches(p,end):
                        count+=1
                        if count>=4:
                            self.anchor=p;self.path=None;self.current=p
                            self.log('arrived',name=name,ack=d.ack,receive=row['metadata']['receive_time']['value'],q=p['jt_cur_pos'],tcp=p['tl_cur_pos'])
                            self.active=None
                            return
                    else:count=0
            time.sleep(.004)
        raise TimeoutError("运动到位超时")
    def stop(self):
        if self.stopped:return
        self.stopped=True
        d=self.active
        old=signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        try:
            if d:d.seal()
            ambiguous=bool(d and d.started and (not d.done.is_set() or d.error is not None or not d.ack))
            if not self.sent:return
            print("发生中断，正在请求停臂。未自动松手。请现场核实停止，必要时使用硬件急停。",file=sys.stderr)
            ack=False;error=None
            try:
                request(self.io,"StopMotion",())
                ack=True
            except BaseException as e:error=type(e).__name__
            after=time.monotonic_ns();until=time.monotonic()+2.5
            seen=False
            while time.monotonic()<until:
                with self.lock:rows=list(self.history)
                if len(rows)>=3 and 0<=(time.monotonic_ns()-rows[-1]["metadata"]["receive_time"]["value"])<200000000 and confirm_stop(rows,after):
                    seen=True
                    if time.monotonic_ns()-after>=500000000:break
                else:seen=False
                time.sleep(.01)
            ok=ack and seen and not ambiguous and not self.rx.error and not self.failure
            result="新反馈显示已停止且队列为零" if ok else "停止未核实，须现场处置，不得续发"
            print(result,file=sys.stderr)
            self.log("stop",rpc_ack=ack,barrier_ns=after,post_stop_idle=seen,unresolved=ambiguous,error=error,result=result,
                     tail=[dict(recv_ns=r['metadata']['receive_time']['value'],batch=r['receive_call_index'],
                     frame=r['packet']['frame_cnt'],queue=r['packet']['mc_queue_len'],done=r['packet']['motion_done']) for r in rows[-3:]])
        finally:signal.signal(signal.SIGINT,old)
def matches(p,target):
    return delta(vec(p["jt_cur_pos"]),vec(target["jt_cur_pos"]))<=.25 and close(p["tl_cur_pos"],target["tl_cur_pos"])
def expect(p,target):
    require(stationary(p) and matches(p,target),"静止点变化或不在指定点")
def guard_path(item,p):
    t=p['tl_cur_pos']
    if item["travel"]:require(t[2]>=item["z"],"平移低于净空")
    if 'pick_bounds' in item:
        lo,hi=item['pick_bounds']
        require(all(x<=v<=y for x,v,y in zip(lo,t[:3],hi)),"抓取阶段越过 AGV 局部界限")
    a=item['start']['tl_cur_pos'];b=item['end']['tl_cur_pos']
    if item["vertical"]:require(math.dist(t[:2],a[:2])<=1 and angle(a,t)<=.5 and t[2]>=a[2]-1,"垂直抬升偏离")
    if item['kind']=="MoveL":
        x=np.array(t[:3]);y=np.array(a[:3]);v=np.array(b[:3])-y
        u=np.clip((x-y)@v/max(1e-12,v@v),0,1)
        require(np.linalg.norm(x-y-v*u)<=2.,"直线路径偏离")
def session(kind,fn):
    front()
    with exclusive():
        log=dp.Log(kind)
        try:
            fn(log);log("finished");return 0
        except (Exception,KeyboardInterrupt) as exc:
            print("已中止",type(exc).__name__,str(exc),file=sys.stderr)
            log("abort",kind=type(exc).__name__,reason=str(exc))
            return 2
        finally:log.close()
