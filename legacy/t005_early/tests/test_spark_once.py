"""Protocol-only doubles. Never bind an actual socket, connect, run SSH, or load Spark."""
import io,struct,sys,unittest,tempfile,hashlib,zipfile,json,contextlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import spark_login as login
def protocol():
    # Compile only the three pure protocol helpers, leaving the deployment entry untouched.
    code=login.REMOTE.split("def main():")[0].replace("import hashlib,os,pwd,","import hashlib,os,")
    d={"__name__":"offline_t005"}
    exec(compile(code,"offline","exec"),d)
    d["socket"]=NS(AF_UNIX=1,SOCK_STREAM=1,SOL_SOCKET=1,SO_PEERCRED=17,socket=None)
    return NS(**{k:d[k] for k in ("serve","head","receive","peer","socket")})
def digest(b):return hashlib.sha256(b).hexdigest().encode()
def request(mark=False):
    obj=dict(name="D435i",allow_motion=False,warmup_frames=30,serial="111",frames=[{"sha256":{"rgb.png":"stub"}} for i in range(3)])
    if mark:obj["source"]="SYNTHETIC_V1"
    raw=json.dumps(obj).encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        z.writestr("session.json",raw)
        for i in range(9):z.writestr(str(i),b"")
    blob=stream.getvalue()
    return b"S"+b"a"*32+digest(raw)+digest(blob)+blob
class Fake:
    def __init__(self,data=b"",uid=500):
        self.buffer=io.BytesIO(data);self.uid=uid;self.sent=[];self.accepted=0
    def __enter__(self):return self
    def __exit__(self,*_):pass
    def settimeout(self,n):pass
    def getsockopt(self,*args):return struct.pack("3i",1,self.uid,7)
    def recv(self,n):return self.buffer.read(n)
    def sendall(self,data):self.sent.append(data)
    def bind(self,s):self.binding=s
    def listen(self,n):pass
    def accept(self):
        self.accepted+=1
        return self.queue.pop(0),None
class Receiver(unittest.TestCase):
    def trial(self,query,uid=500):
        lib=protocol()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=root/"receipt";receipt.write_bytes(b"proof")
            self.server=Fake()
            self.send=Fake(request(),uid);self.query=Fake(query)
            self.server.queue=[self.send,self.query,Fake(request())]
            self.fn=Mock(return_value=(b"reply",receipt))
            e=NS(ADDRESS=b"\0test_only",BASE=root,LIMIT=8000000,_process=self.fn)
            with patch.object(lib.socket,"socket",return_value=self.server),contextlib.redirect_stdout(io.StringIO()):
                lib.serve(e,500)
    def test_one_site_receipt(self):
        self.trial(b"R"+b"a"*32)
        self.fn.assert_called_once()
        self.assertEqual(self.fn.call_args.args[1],"site")
        self.assertEqual(self.query.sent,[b"proof"])
        self.assertEqual(self.send.sent,[b"reply"])
        self.assertEqual(self.server.accepted,2)
    def test_bad_nonce(self):
        with self.assertRaises(RuntimeError):self.trial(b"R"+b"b"*32)
        self.fn.assert_called_once();self.assertFalse(self.query.sent)
    def test_wrong_uid(self):
        with self.assertRaises(RuntimeError):self.trial(b"R"+b"a"*32,501)
        self.fn.assert_not_called()
    def test_no_repeat_S(self):
        with self.assertRaises(RuntimeError):self.trial(request())
        self.fn.assert_called_once();self.assertFalse(self.query.sent)
    def test_guards(self):
        data=request()
        for bad in [b"T"+data[1:],data[:-1],request(True),data[:33]+b"0"*64+data[97:],data[:30]]:
            with self.assertRaises(RuntimeError):protocol().head(bad)
    @unittest.skipUnless(sys.platform=="win32" and (login.ROOT/"lib/spark.host").is_file(),"Windows SSH installation")
    def test_listener_is_only_ssh_client(self):
        args=login.command()
        for item in ("-tt","none","ProxyJump=none","ProxyCommand=none","NumberOfPasswordPrompts=1","StrictHostKeyChecking=yes","ForwardAgent=no","ClearAllForwardings=yes","HostKeyAlgorithms=ssh-ed25519"):
            self.assertIn(item,args)
        self.assertIn("sha256sum -c --quiet DEPLOY_SHA256.txt",args[-1])
        self.assertIn("umask 077",args[-1])
        self.assertIn("ALLOW_MOTION=0",args[-1])
        self.assertEqual(args[-2],f"{login.SERVER_USER}@{login.IP}")
if __name__=="__main__":unittest.main()
