"""T005 operator login. The parent never receives, records or passes a password."""
import argparse,base64,hashlib,os,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
IP=os.environ.get("SPARK_SSH_HOST","<SPARK_SSH_HOST>")
FINGERPRINT=os.environ.get("SPARK_SSH_FINGERPRINT","<SPARK_SSH_FINGERPRINT>")
PROJECT=os.environ.get("FAST_RUA_ROOT","/path/to/fast-rua-spark")
SERVER_USER=os.environ.get("SPARK_SERVER_USER","<SPARK_SERVER_USER>")
PEER_USER=os.environ.get("SPARK_SSH_USER","<SPARK_SSH_USER>")
MANIFEST="05875434305d2fadc84c772aef7a3ddd2c76929b22e287556db7142d9af9928a"
REMOTE=r'''
import hashlib,os,pwd,re,socket,struct,sys,time,io,json,zipfile
from pathlib import Path
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def peer(c,uid):
    pid,who,group=struct.unpack("3i",c.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,struct.calcsize("3i")))
    need(pid>0 and who==uid,"peer uid mismatch")
def receive(c,n,deadline):
    data=bytearray()
    while True:
        left=deadline-time.monotonic()
        need(left>0,"timeout")
        c.settimeout(min(30.,left))
        chunk=c.recv(min(65536,n+1-len(data)))
        if not chunk:break
        data.extend(chunk)
        need(len(data)<=n,"size")
    return bytes(data)
def head(data):
    need(len(data)>161 and data[:1]==b"S","only site S")
    nonce=data[1:33]
    pin=data[33:97].decode("ascii")
    need(re.fullmatch(b"[0-9a-f]{32}",nonce) and re.fullmatch("[0-9a-f]{64}",pin),"header")
    need(pin not in ("a7d2985e304f416152a7d617c4253e0ce6e189bbf9d0ad8796532a94e94c3335","18e58b859829407359a23862da2f19695ece6ff95f5312d8e787f84f4859126e"),"archive or synthetic")
    need(data[97:161]==hashlib.sha256(data[161:]).hexdigest().encode(),"payload digest")
    with zipfile.ZipFile(io.BytesIO(data[161:])) as z:
        need(len(z.infolist())==10 and z.namelist().count("session.json")==1,"session")
        rec=z.getinfo("session.json")
        need(rec.file_size<=262144 and rec.compress_type==zipfile.ZIP_STORED,"session size")
        raw=z.read(rec)
        need(hashlib.sha256(raw).hexdigest()==pin,"session pin")
        row=json.loads(raw)
        need("source" not in row and row["allow_motion"] is False and row["warmup_frames"]==30 and "D435I" in row["name"].upper() and "SYNTH" not in row["name"].upper() and row["serial"]!="000000000000","site only")
        banned={"f718dd6148efbecac970271a57ed328ed3f4a7d1143e65373d77571e7c277789","cf3e3735b5ab9c65d9c8b94005c5e82458603f181cb4d30d2048619db9aba92f","940b6cb141a0a5a0a6d907f702ef0835bff12506bf78ee4f070cd51b706bdd0e"}
        need(len(row["frames"])==3 and not any(f["sha256"]["rgb.png"] in banned for f in row["frames"]),"archived frames")
    return nonce,pin
def serve(e,uid):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.bind(e.ADDRESS)
        s.listen(1)
        deadline=time.monotonic()+2400.
        print("T005 READY",flush=True)
        s.settimeout(2400.)
        with s.accept()[0] as c:
            peer(c,uid)
            data=receive(c,e.LIMIT+161,deadline)
            nonce,pin=head(data)
            wire,receipt=e._process(data[1:],"site",pin)
            path=Path(receipt)
            need(path.resolve().is_relative_to(e.BASE.resolve()) and not path.is_symlink() and path.is_file(),"receipt location")
            c.settimeout(30.)
            c.sendall(wire)
        s.settimeout(90.)
        with s.accept()[0] as c:
            peer(c,uid)
            need(receive(c,33,time.monotonic()+60.)==b"R"+nonce,"receipt nonce")
            c.sendall(path.read_bytes())
    print("T005 DONE",flush=True)
def main():
    os.umask(0o077)
    need(os.environ.get("ALLOW_MOTION")=="0" and pwd.getpwuid(os.geteuid()).pw_name==os.environ.get("SPARK_SERVER_USER","<SPARK_SERVER_USER>"),"user or mode")
    root=Path.cwd()
    src=root/".scratch/t004_final_1217/rua"
    need(src.resolve()==src,"source path")
    mf=(src/"DEPLOY_SHA256.txt").read_bytes()
    need(hashlib.sha256(mf).hexdigest()=="05875434305d2fadc84c772aef7a3ddd2c76929b22e287556db7142d9af9928a","manifest")
    entry=src/"spark_once.py"
    need(entry.resolve()==entry and hashlib.sha256(entry.read_bytes()).hexdigest().encode() in mf,"entry")
    sys.path.insert(0,str(src))
    import spark_once as e
    need(Path(e.__file__).resolve()==entry,"module")
    base=root/".scratch/t005_live_1220"
    need(base.resolve()==base,"target path")
    base.mkdir(mode=0o700,exist_ok=True)
    need(base.stat().st_uid==os.geteuid() and not base.stat().st_mode&0o077,"non-private base")
    for name in ("consumed","runs"):
        dest=base/name
        need(dest.resolve()==dest,"ledger path")
        dest.mkdir(mode=0o700,exist_ok=True)
    e.BASE=base
    need(e.ADDRESS in (b"\x00t004.rua.final.1217","\x00t004.rua.final.1217"),"socket identity")
    serve(e,pwd.getpwnam(os.environ.get("SPARK_SSH_USER","<SPARK_SSH_USER>")).pw_uid)
if __name__=="__main__":
    try:main()
    except (Exception,KeyboardInterrupt) as exc:
        print("T005 STOP",type(exc).__name__,str(exc) if type(exc)==RuntimeError and len(str(exc))<40 else "",flush=True)
        sys.exit(2)
'''
def command():
    ssh=Path(os.environ['SystemRoot'])/'System32/OpenSSH/ssh.exe'
    key=ROOT/"lib/spark.host"
    if not ssh.is_file() or not key.is_file() or key.resolve()!=key:raise ValueError("本机缺系统 SSH 或主机公钥")
    data=key.read_bytes()
    if hashlib.sha256(data).hexdigest()!="374a4d3e6a74f8c78b2e2c85f5a8e6ea528080d05d6e7fe44a871e1d66c44135":raise ValueError("主机公钥文件异常")
    host,kind,blob=data.decode("ascii").split()
    fp="SHA256:"+base64.b64encode(hashlib.sha256(base64.b64decode(blob,validate=True)).digest()).decode().rstrip("=")
    if (host,kind,fp)!=(IP,"ssh-ed25519",FINGERPRINT):raise ValueError("ED25519 指纹不符")
    compile(REMOTE,"t005_server","exec")
    args=[str(ssh),"-tt","-F","none","-p","22"]
    for option in ("StrictHostKeyChecking=yes","HostKeyAlgorithms=ssh-ed25519","UpdateHostKeys=no",
                   "UserKnownHostsFile="+key.as_posix(),"GlobalKnownHostsFile=none","ProxyJump=none",
                   "ProxyCommand=none","ForwardAgent=no","ForwardX11=no","ClearAllForwardings=yes",
                   "ControlMaster=no","ControlPath=none","ConnectionAttempts=1","ConnectTimeout=10",
                   "NumberOfPasswordPrompts=1","PreferredAuthentications=password","PubkeyAuthentication=no",
                   "KbdInteractiveAuthentication=no","BatchMode=no","ServerAliveInterval=20","ServerAliveCountMax=3"):
        args+=["-o",option]
    remote=("set -eu; umask 077; cd "+shlex.quote(PROJECT)+"; "
            "(cd .scratch/t004_final_1217/rua && printf '%s  %s\\n' "+MANIFEST+" DEPLOY_SHA256.txt | sha256sum -c --quiet - && sha256sum -c --quiet DEPLOY_SHA256.txt) || exit 2; "
            "export ALLOW_MOTION=0; exec envs/real-d435i/bin/python -I -B -c "+shlex.quote(REMOTE))
    return args+[SERVER_USER+"@"+IP,remote]
def main():
    p=argparse.ArgumentParser(description="Windows 控制台单次登录，口令只输入给系统 ssh.exe。",allow_abbrev=False)
    p.add_argument("--once",action="store_true")
    a=p.parse_args()
    args=command()
    if not a.once:
        print("本地检查通过，主机公钥匹配。未登录，未启动接收器。")
        return 0
    if sys.platform!="win32" or not all(f.isatty() for f in (sys.stdin,sys.stdout,sys.stderr)):
        print("请在本机前台控制台运行，不可重定向。");return 2
    print("仅在系统 SSH 提示处输入服务端用户口令。出现 T005 READY 后保留此窗口。",flush=True)
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("SSH_")}
    env.update(SSH_ASKPASS_REQUIRE="never",ALLOW_MOTION="0")
    return subprocess.call(args,env=env)
if __name__=="__main__":raise SystemExit(main())
