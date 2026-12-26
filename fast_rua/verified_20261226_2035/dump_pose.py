"""T005 passive FR3C state reader. No controller commands or driver initialization."""
import argparse, datetime as dt, hashlib, json, math, os, sys, time, uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HOST=os.environ.get("FR3C_HOST","<FR3C_ROBOT_IP>")
PROFILE="field_20261029_954"
READER="669a95159b062e14f93a64ebcf2037f3f2c75f1f4222ec2a33669ff44884539f"
LAYOUT="64aeb5cee8de23c9ef000f6a40551300ab788bc4711f867a8e592ef264a61a78"
ZERO=("main_code","sub_code","EmergencyStop","collisionState","safety_stop0_state","safety_stop1_state","tool","user")
IDLE=dict(robot_state=1,motion_done=1,mc_queue_len=0,program_state=1)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def strict_json(data):
    def pairs(rows):
        require(len(dict(rows))==len(rows),"重复字段")
        return dict(rows)
    r=json.loads(data,object_pairs_hook=pairs)
    json.dumps(r,allow_nan=False)
    return r
def local_file(p,sha=None):
    require(p.is_absolute() and p.is_relative_to(ROOT) and p.resolve()==p and not p.is_symlink() and p.is_file() and p.stat().st_nlink==1,"路径不合规")
    d=p.read_bytes()
    if sha:require(digest(d)==sha,p.name+" 哈希异常")
    return d
def checked_lib(rel,pin):
    p=ROOT/"lib"/rel
    data=local_file(p,pin)
    ns={"__name__":"t005_"+p.stem,"__file__":str(p)}
    exec(compile(data,str(p),"exec"),ns)
    return ns
def receiver():
    src=checked_lib("vendor129/fr3c_readonly.py",READER)
    require(src["PORT"]==20004,"状态端口不符")
    local_file(ROOT/"lib/vendor129/configs/fr3c_state_layout_field_20261029_954.json",LAYOUT)
    return src["FR3CReadOnly"](HOST,timeout_s=1.,host_clock_id="windows_monotonic_ns",epoch_id=uuid.uuid4().hex,state_profile=PROFILE)
def scalar(x):
    require(type(x) in (float,int) and math.isfinite(x),"数值无效")
    return float(x)
def vec(x,n=6):
    require(isinstance(x,(list,tuple)) and len(x)==n,"向量维数错误")
    return [scalar(a) for a in x]
def delta(a,b):return max(abs(x-y) for x,y in zip(a,b,strict=True))
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
def new_id():return dt.datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8]
def save(path,obj):
    data=(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
    require(path.parent.resolve()==path.parent and path.parent.is_relative_to(ROOT),"输出路径异常")
    temp=path.with_suffix("."+uuid.uuid4().hex+".part")
    with temp.open("xb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    require(not os.path.lexists(path),"拒绝覆盖记录")
    os.rename(temp,path)
    return digest(data)
class Log:
    def __init__(self,kind):
        self.id=new_id()
        self.path=ROOT/"logs"/(kind+"_"+self.id+".jsonl")
        require(self.path.parent.resolve()==self.path.parent,"日志目录异常")
        self.f=self.path.open("x",encoding="utf-8")
        self("start",kind=kind)
    def __call__(self,event,**data):
        self.f.write(json.dumps(dict(utc=stamp(),ns=time.monotonic_ns(),event=event,**data),ensure_ascii=False,allow_nan=False)+"\n")
        self.f.flush(); os.fsync(self.f.fileno())
    def close(self):self.f.close()
def check(row,live=False,idle=True):
    md=row["metadata"]; rt=md["receive_time"]
    require(md["state_profile"]==PROFILE and md["layout_sha256"]==LAYOUT and rt["clock_id"]=="windows_monotonic_ns" and rt["unit"]=="ns" and type(rt["value"]) is int,"时标或布局不符")
    require(0<=time.monotonic_ns()-rt["value"]<=200000000,"反馈过期")
    p=row["packet"]
    flags={k:0 for k in ZERO}
    if idle:flags.update(IDLE)
    if live:flags.update(robot_mode=1,rbtEnableState=1,program_state=1)
    for k,v in flags.items():require(type(p[k]) is int and p[k]==v,"状态不符 "+k+"="+str(p[k]))
    require(p['robot_state'] in (1,2) and p['motion_done'] in (0,1),"异常运动状态")
    for k in ("jt_cur_pos","tl_cur_pos","actual_qd"):vec(p[k])
    if idle:require(max(map(abs,p["actual_qd"]))<=.1,"关节未静止")
    return p
def sample(rx):
    end=time.monotonic()+5
    rows=[];last=None
    while time.monotonic()<end:
        require(not rx.error,"状态连接异常")
        batch=rx.drain_packets();rx.drain_chunks()
        for row in batch:
            p=check(row)
            f=p["frame_cnt"]&255
            if last is not None:require((f-last)%256==1,"反馈帧不连续")
            last=f
            if rows:
                start=rows[0]['packet']
                require(delta(start['jt_cur_pos'],p['jt_cur_pos'])<=.05 and delta(start['tl_cur_pos'],p['tl_cur_pos'])<=.3,"读取期间姿态变化")
            if not rows or row["receive_call_index"]>rows[-1]["receive_call_index"]:rows.append(row)
            else:rows[-1]=row
        if len(rows)>=5 and rows[-1]["metadata"]["receive_time"]["value"]-rows[0]["metadata"]["receive_time"]["value"]>=100000000:break
        time.sleep(.005)
    else:raise TimeoutError("未取得足量连续反馈")
    require(not rx.error,"状态连接异常")
    r=rows[-1];p=check(r)
    return dict(schema="T005_POSE_V1",utc=stamp(),host=HOST,profile=PROFILE,layout=LAYOUT,
        jt_cur_pos=vec(p["jt_cur_pos"]),tl_cur_pos=vec(p["tl_cur_pos"]),units=["deg","mm,deg"],
        flags={k:p[k] for k in (*ZERO,*IDLE,"robot_mode","rbtEnableState")},frame_cnt=last,
        receive_ns=r["metadata"]["receive_time"]["value"],receive_batches=len(rows),
        stationary_ok=True,motion_write_count=0)
def main():
    parser=argparse.ArgumentParser(description="T005 只读测姿。静止后执行 --read，仅保存合格原件。",allow_abbrev=False)
    parser.add_argument("--read",action="store_true")
    args=parser.parse_args()
    if not args.read:
        receiver()
        print("本地状态布局通过。未连接设备。")
        return 0
    log=Log("pose")
    try:
        rx=receiver()
        try:
            rx.start()
            result=sample(rx)
        finally:rx.close()
        path=ROOT/"poses"/(log.id+".json")
        pin=save(path,result)
        log("pose_saved",file=path.name,sha256=pin,motion_write_count=0)
        print("静止读姿通过。保存的是测量记录，不锁定机械臂。")
        print("J1-J6 (deg)",result["jt_cur_pos"])
        print("TCP (mm,deg)",result["tl_cur_pos"])
        print("本机原件",path,"\nSHA256",pin)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        log("failed",error=type(exc).__name__,reason=str(exc),motion_write_count=0)
        print("测姿停止，未生成合格点位。",type(exc).__name__,str(exc),file=sys.stderr)
        return 2
    finally:log.close()
if __name__=="__main__":raise SystemExit(main())
