"""T005 single static RGB-D session. One inference over the existing RUA1 protocol."""
import sys,os,re,subprocess,time,secrets,datetime as dt,json,importlib
from contextlib import contextmanager
from pathlib import Path
import dump_pose as dp
from dump_pose import ROOT,require,digest,local_file,strict_json
from arm_io import read_pose,close,yes
from record_observation import sample as stationary_sample
CLIENT=ROOT/"lib/vision"
MANIFEST="46a303d0324f55e303ac7a32d196b41edc0401daf86d0213dcf583e19268bc45"
HOST_SHA="374a4d3e6a74f8c78b2e2c85f5a8e6ea528080d05d6e7fe44a871e1d66c44135"
WIRE="RUA1"
ENDPOINT="t004.rua.final.1217"
def modules():
    names=("evidence","depth","vision","packet","check_rua","contract","capture_win")
    mf=local_file(CLIENT/"SOURCE_SHA256.txt",MANIFEST)
    pins={n:h for h,n in [l.split("  ") for l in mf.decode().splitlines()]}
    for name in names:local_file(CLIENT/(name+".py"),pins[name+".py"])
    if str(CLIENT) not in sys.path:sys.path.insert(0,str(CLIENT))
    mods={}
    for name in names:
        mod=importlib.import_module(name)
        require(Path(mod.__file__).resolve()==CLIENT/(name+".py"),"视觉模块来源不符")
        mods[name]=mod
    require(mods['contract'].WIRE==WIRE,"视觉协议版本不符")
    return mods['contract'],mods['packet'],mods['capture_win']
@contextmanager
def color_lock():
    import ctypes
    from ctypes import wintypes as w
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.argtypes=[w.LPVOID,w.BOOL,w.LPCWSTR]
    kernel.CreateMutexW.restype=w.HANDLE
    kernel.CloseHandle.argtypes=[w.HANDLE]
    kernel.CloseHandle.restype=w.BOOL
    ctypes.set_last_error(0)
    handle=kernel.CreateMutexW(None,False,r"Global\T004_D435i_Color_v1")
    err=ctypes.get_last_error()
    try:
        require(handle and not err,"彩色相机已被占用或无法保证独占，先关闭预览")
        yield
    finally:
        if handle:kernel.CloseHandle(handle)
def ssh_args():
    key=ROOT/"lib/spark.host"
    local_file(key,HOST_SHA)
    ssh=Path(os.environ['SystemRoot'])/'System32/OpenSSH/ssh.exe'
    args=[str(ssh),"-T"]
    for option in ("BatchMode=yes","StrictHostKeyChecking=yes","UpdateHostKeys=no","ConnectionAttempts=1","HostKeyAlgorithms=ssh-ed25519","UserKnownHostsFile="+key.as_posix(),"GlobalKnownHostsFile=none","ProxyJump=none","ProxyCommand=none","ClearAllForwardings=yes","ForwardAgent=no","ControlMaster=no","ControlPath=none","ConnectTimeout=8","HostName="+os.environ.get("SPARK_SSH_HOST","<SPARK_SSH_HOST>"),"User="+os.environ.get("SPARK_SSH_USER","<SPARK_SSH_USER>")):
        args+=["-o",option]
    return args+["-p","22","spark"]
def listener(raw):
    for line in raw.decode("ascii","replace").splitlines():
        row=line.split()
        if len(row)==8 and row[7]=="@"+ENDPOINT and row[4]=="0001" and row[5]=="01" and int(row[3],16)&0x10000:
            return True
    return False
def check_ready():
    result=subprocess.run(ssh_args()+["cat /proc/net/unix"],stdin=subprocess.DEVNULL,capture_output=True,timeout=14)
    require(result.returncode==0 and listener(result.stdout),"Spark RUA1 未监听或无法确认，未占用相机")
def direct(payload):
    bridge="""python3 -I -B -c 'import sys,socket,shutil;s=socket.socket(socket.AF_UNIX);s.settimeout(300);s.connect(bytes([0])+b"t004.rua.final.1217");s.sendall(sys.stdin.buffer.read());s.shutdown(1);shutil.copyfileobj(s.makefile("rb"),sys.stdout.buffer)'"""
    res=subprocess.run(ssh_args()+[bridge],input=payload,capture_output=True,timeout=315)
    require(res.returncode==0 and res.stdout,"Spark RUA1 未响应，不重发")
    return res.stdout
def snapshot(q,t):
    rx=dp.receiver()
    try:
        rx.start();s=stationary_sample(rx)
    finally:rx.close()
    require(dp.delta(s["jt_cur_pos"],q)<=.1 and close(s["tl_cur_pos"],t),"与所选观察位不一致")
    return s
def fresh(meta):
    age=(dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(meta["utc"])).total_seconds()
    elapsed=(time.monotonic_ns()-meta["start_ns"])*1e-9
    require(0<=age<300 and 0<=elapsed<300 and abs(age-elapsed)<2.,"视觉已过期或时钟改变")
def camera_id(serial):
    require(serial.isdecimal() and digest(serial.encode("ascii"))==local_file(ROOT/"viewer/camera.sha256").decode().strip(),"相机身份不符")
def preview(folder,parts,mask,gate,target):
    import cv2,numpy as np
    img=cv2.imdecode(np.frombuffer(parts[target+"/rgb.png"],np.uint8),1)
    binary=cv2.imdecode(np.frombuffer(mask,np.uint8),0)
    require(binary.shape==(480,640) and img.shape==(480,640,3),"图像尺寸异常")
    require(not any(np.any(edge) for edge in [binary[0],binary[-1],binary[:,0],binary[:,-1]]),"掩码贴边，目标可能被裁切")
    overlay=img.copy()
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay,contours,-1,(255,215,0),2)
    cv2.circle(overlay,tuple(gate["pixel"]),7,(65,255,80),2)
    ok,buf=cv2.imencode(".png",np.concatenate((img,overlay),axis=1))
    require(ok,"无法生成本地预览")
    path=folder/"review.png"
    with path.open('xb') as f:f.write(buf.tobytes())
    return digest(buf.tobytes())
def observe(pose,log):
    os.environ["ALLOW_MOTION"]="0"
    c,p,cap=modules()
    q,t,pin_pose=read_pose(pose)
    check_ready()
    log("spark_socket_present",protocol=WIRE)
    folder=ROOT/"sessions"/log.id
    folder.mkdir(exist_ok=False)
    capture=folder/"capture"
    with color_lock():
        import pyrealsense2 as rs
        devices=[d for d in rs.context().query_devices() if d.get_info(rs.camera_info.name).lower().split()[-1:]==['d435i']]
        require(len(devices)==1,"D435i 数量异常")
        serial=devices[0].get_info(rs.camera_info.serial_number)
        camera_id(serial)
        del devices
        before=snapshot(q,t)
        mark=dict(start_ns=time.monotonic_ns(),utc=dp.stamp(),pose_sha=pin_pose)
        cap.capture(capture,serial)
        after=snapshot(q,t)
    require(close(before['tl_cur_pos'],after['tl_cur_pos']) and dp.delta(before['jt_cur_pos'],after['jt_cur_pos'])<=.1,"采集前后姿态有变化")
    pin=digest(local_file(capture/"session.json"))
    info,parts=c.batch(capture,pin,serial,"site")
    require(dt.datetime.fromisoformat(mark['utc'])<=dt.datetime.fromisoformat(info["frames"][0]["host_utc"])<=dt.datetime.fromisoformat(after["utc"]),"采集时标")
    print("仅本机目录",capture)
    yes("核对脱敏和现场许可，仅将本批三帧 RGB-D 及相机元数据直发 Spark 做一次识别","SPARK")
    fresh(mark)
    nonce=secrets.token_hex(16);payload=p.pack(parts)
    c.claim(ROOT/"sessions"/"claimed",pin,nonce,digest(parts[c.TARGET+"/rgb.png"]))
    log("spark_request",session=pin,protocol=WIRE,nonce=nonce)
    wire=direct(b"S"+(nonce+pin+digest(payload)).encode()+payload)
    require(len(wire)>64 and digest(wire[64:]).encode()==wire[:64],"回包校验失败")
    reply=wire[64:];receipt=direct(b"R"+nonce.encode())
    with (folder/"reply.bin").open("xb") as f:f.write(reply)
    with (folder/"spark.json").open("xb") as f:f.write(receipt)
    gate=c.verify(info,parts,nonce,"site",reply,strict_json(receipt))
    require(gate["code"]=="OK" and gate["reasons"]==[] and gate['xyz'] is not None,"RUA 拒识 "+gate["code"])
    fresh(mark)
    files=p.unpack(reply,("result.json",c.MASK))
    review=preview(folder,parts,files[c.MASK],gate,c.TARGET)
    record=dict(**mark,session=pin,nonce=nonce,reply=digest(reply),receipt=digest(receipt),review=review,run=log.id,before=before,after=after)
    h=dp.save(folder/"observation.json",record)
    log("vision_pass",record_sha=h,review=review)
    print("仅完成视觉核验，未运动。批次",log.id,"本机查看",folder/"review.png")
def load(batch,pose):
    require(re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}",batch),"批号格式不符")
    c,p,_=modules()
    path=ROOT/"sessions"/batch;cap=path/"capture"
    require(path.resolve()==path and cap.resolve()==cap,"会话目录异常")
    mark=strict_json(local_file(path/"observation.json"))
    require(mark["run"]==batch,"批号不一致")
    fresh(mark)
    q,t,h=read_pose(pose)
    require(h==mark["pose_sha"],"观察位摘要变化")
    for label in ("before","after"):
        m=mark[label]
        require(m["stationary_ok"] is True and dp.delta(m["jt_cur_pos"],q)<=.1 and close(m["tl_cur_pos"],t),"采集姿态变化")
    serial=strict_json(local_file(cap/"session.json",mark["session"]))["serial"]
    camera_id(serial)
    info,parts=c.batch(cap,mark["session"],serial,"site")
    reply=local_file(path/"reply.bin",mark["reply"])
    gate=c.verify(info,parts,mark["nonce"],"site",reply,strict_json(local_file(path/"spark.json",mark["receipt"])))
    require(gate['code']=="OK" and not gate['reasons'],"视觉拒识")
    local_file(path/"review.png",mark['review'])
    require(not (ROOT/'sessions'/('used-'+mark['session'])).exists(),"视觉批次已消费")
    return mark,dp.vec(gate['xyz'],3),q,t
