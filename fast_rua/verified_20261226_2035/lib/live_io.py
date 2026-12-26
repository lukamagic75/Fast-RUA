"""Independent one-shot XMLRPC and passive 954 bridge. No SDK/hand imports."""
import copy
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
import xmlrpc.client

PROFILE='field_20261029_954'
READ={'GetForwardKin'}
WRITE={'MoveJ','ImmStopJOG','StopMotion'}

class OneShotTransport(xmlrpc.client.Transport):
    def __init__(self,timeout,response_timeout=None):
        super().__init__(); self.timeout=timeout; self.response_timeout=response_timeout or timeout
    def make_connection(self,host):
        self.close()
        c=DeadlineConnection(host,timeout=self.timeout,response_timeout=self.response_timeout)
        self._connection=(host,c)
        return c
    def request(self,host,handler,request_body,verbose=False):
        try:return self.single_request(host,handler,request_body,verbose)
        finally:self.close()

class DeadlineConnection(http.client.HTTPConnection):
    """Connect/send retains short timeout; only response wait differs for blocking MoveJ."""
    def __init__(self,*args,response_timeout,**kwargs):
        super().__init__(*args,**kwargs);self.response_timeout=response_timeout
    def getresponse(self):
        if self.sock is not None:self.sock.settimeout(self.response_timeout)
        return super().getresponse()

class RPC:
    def __init__(self,host,log,*,write=False,timeout=2.,motion_response_timeout=None):
        expected=os.environ.get('FR3C_HOST','<FR3C_ROBOT_IP>')
        if host!=expected or not 0<timeout<=2:raise ValueError('fixed host/timeout')
        if motion_response_timeout is not None and (type(motion_response_timeout) not in (int,float) or not math.isfinite(motion_response_timeout) or not 0<motion_response_timeout<=122):raise ValueError('motion response timeout')
        self.host=host;self.log=log;self.write=write;self.timeout=timeout;self.motion_response_timeout=motion_response_timeout
    def call(self,method,*args):
        if method not in READ|WRITE or (method in WRITE and not self.write):raise ValueError('method denied before connection')
        if method=='MoveJ' and self.motion_response_timeout is None:raise ValueError('explicit blocking motion response limit required')
        response_timeout=self.motion_response_timeout if method=='MoveJ' else self.timeout
        rec={'method':method,'args':args,'start_ns':time.monotonic_ns(),'connect_send_timeout_s':self.timeout,'response_timeout_s':response_timeout}
        self.log.append(rec)
        try:
            # No shared connection or mutex: stop channels remain independent.
            with xmlrpc.client.ServerProxy('http://'+self.host+':20003',transport=OneShotTransport(self.timeout,response_timeout)) as proxy:
                value=getattr(proxy,method)(*args)
            rec['result']=value
            return value
        except Exception as e:
            rec['error']=repr(e);raise
        finally:rec['end_ns']=time.monotonic_ns()

def vector(x):
    if not isinstance(x,(list,tuple)) or len(x)!=6 or any(type(v) not in (int,float) or not math.isfinite(v) for v in x):raise ValueError('invalid vector')
    return tuple(x)

def validated(r,clock,epoch,now_ns,max_age):
    m=r['metadata'];p=r['packet'];rt=m['receive_time']
    if m['state_profile']!=PROFILE or rt['clock_id']!=clock or rt['unit']!='ns' or rt['meaning']!='receive' or m['receive_clock_epoch_id']!=epoch:raise ValueError('clock/profile identity')
    if type(rt['value']) is not int or not 0<=now_ns-rt['value']<=max_age*1e9:raise ValueError('stale receipt')
    if type(r['sequence']) is not int or r['sequence']<=0:raise ValueError('sequence')
    for k in ('main_code','sub_code','EmergencyStop','collisionState','safety_stop0_state','safety_stop1_state','tool','user'):
        if type(p[k]) is not int or p[k]!=0:raise ValueError('fault/coordinate '+k)
    if type(p['robot_state']) is not int or p['robot_state'] not in (1,2,3):raise ValueError('unknown robot_state')
    if type(p['motion_done']) is not int or p['motion_done'] not in (0,1):raise ValueError('invalid done')
    vector(p['jt_cur_pos']);vector(p['actual_qd']);vector(p['tl_cur_pos'])
    return r

def idle(r,target=None):
    p=r['packet']
    return p['robot_state']==1 and p['motion_done']==1 and max(map(abs,p['actual_qd']))<=.1 and (target is None or max(abs(a-b) for a,b in zip(p['jt_cur_pos'],target))<=.5)

def frozen_receiver(host,clock,epoch):
    base=Path(__file__).parent/'vendor129'
    expected={'fr3c_readonly.py':'669a95159b062e14f93a64ebcf2037f3f2c75f1f4222ec2a33669ff44884539f','configs/fr3c_state_layout_field_20261029_954.json':'64aeb5cee8de23c9ef000f6a40551300ab788bc4711f867a8e592ef264a61a78'}
    for name,digest in expected.items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest:raise ValueError('frozen vendor identity')
    from vendor129.fr3c_readonly import FR3CReadOnly
    return FR3CReadOnly(host,timeout_s=.5,host_clock_id=clock,epoch_id=epoch,state_profile=PROFILE)

class Bridge:
    """Continuously drain, preserve originals; select last complete packet per recv."""
    def __init__(self,receiver,clock,epoch,max_age=.5):
        self.receiver=receiver;self.clock=clock;self.epoch=epoch;self.max_age=max_age
        self.records=[];self.chunks=[];self.batches=[];self.latest=None;self.error=None
        self.lock=threading.Lock();self.done=threading.Event();self.thread=None
        self.connection=None;self.seq=0;self.batch=0;self.received=-1
    def consume(self,records):
        grouped={}
        for r in records:
            self.records.append(copy.deepcopy(r))
            validated(r,self.clock,self.epoch,time.monotonic_ns(),self.max_age)
            cid=r['connection_id']
            if self.connection is None:self.connection=cid
            if cid!=self.connection or r['metadata']['connection_id']!=cid or r['sequence']<=self.seq:raise ValueError('connection/sequence changed')
            self.seq=r['sequence']
            key=r['receive_call_index'];ts=r['metadata']['receive_time']['value']
            if key<self.batch or ts<self.received:raise ValueError('receipt regression')
            grouped[key]=copy.deepcopy(r)
        for key,r in grouped.items():
            ts=r['metadata']['receive_time']['value']
            if key==self.batch:
                # A split drain can expose later packets from the same recv;
                # replace latest but never count it as a second observation.
                if self.batches:self.batches[-1]=r
            else:
                if ts<=self.received:raise ValueError('nonincreasing recv time')
                self.batches.append(r)
            self.latest=r;self.batch=key;self.received=ts
    def pump(self):
        try:
            while not self.done.is_set():
                records=self.receiver.drain_packets();chunks=self.receiver.drain_chunks()
                with self.lock:
                    self.chunks.extend(chunks);self.consume(records)
                    if self.receiver.error:raise RuntimeError(str(self.receiver.error))
                    if self.latest:validated(self.latest,self.clock,self.epoch,time.monotonic_ns(),self.max_age)
                self.done.wait(.005)
        except Exception as e:self.error=repr(e)
    def start(self):
        self.receiver.start()
        self.thread=threading.Thread(target=self.pump,daemon=True);self.thread.start()
    def fresh(self):
        with self.lock:
            if self.error:raise RuntimeError(self.error)
            if self.latest is None:raise LookupError('no complete state yet')
            return copy.deepcopy(validated(self.latest,self.clock,self.epoch,time.monotonic_ns(),self.max_age))
    def next(self,after,deadline):
        while time.monotonic()<deadline:
            try:
                r=self.fresh()
                if r['receive_call_index']>after:return r
            except LookupError:pass
            time.sleep(.005)
        raise TimeoutError('no fresh recv batch')
    def close(self):
        self.done.set();self.receiver.close()
        if self.thread:self.thread.join(1.)
        self.records.extend(self.receiver.drain_packets());self.chunks.extend(self.receiver.drain_chunks())
    def save(self,out):
        for name,rows in [('packets',self.records),('recv_chunks',self.chunks)]:
            (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
        (out/'receiver.json').write_text(json.dumps(self.receiver.diagnostics(),indent=2),encoding='utf-8')

def make_bridge(host,max_age=.5):
    epoch=str(uuid.uuid4());clock='windows_monotonic_ns'
    return Bridge(frozen_receiver(host,clock,epoch),clock,epoch,max_age)

def fk_result(value):
    if not isinstance(value,(list,tuple)) or len(value)!=7 or type(value[0]) is not int or value[0]!=0:raise ValueError('FK rejected')
    return vector(value[1:])
