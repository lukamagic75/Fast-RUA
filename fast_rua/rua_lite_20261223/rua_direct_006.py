"""T005_DIRECT. One stationary visual check, no action interface or RUA1 result."""
import ast,base64,datetime as dt,hashlib,io,json,math,os,shlex,subprocess,sys,time
from pathlib import Path
os.environ['ALLOW_MOTION']='0'
import cv2,numpy as np
import vision_link as v
import dump_pose as dp
from dump_pose import require,digest,local_file,strict_json
from arm_io import exclusive,front,yes,read_pose,close
ROOT=Path(__file__).resolve().parent
DIR=ROOT/'sessions'/'T005_DIRECT_006'
POSE='20261220_152243_26ad2345.json'
POSE_SHA='f8a5513765d952b8165560fe6972213dfb5b578abe4f3cf41529eb64cea7a4b1'
MODEL='Fast-RUA-9B-SFT'
BRIDGE=r'''
import sys,http.client,json
def call(port,path,b=None):
    h=http.client.HTTPConnection('127.0.0.1',port,timeout=165)
    try:
        h.request('GET' if b is None else 'POST',path,b,{'Content-Type':'application/json'})
        r=h.getresponse()
        if r.status!=200:raise RuntimeError('HTTP '+str(r.status))
        raw=r.read(12000001)
        if not 0<len(raw)<=12000000:raise ValueError('size')
        return raw
    finally:h.close()
mode=sys.argv[1]
if mode=='pre':
    with open('/proc/net/unix','rb') as f:
        lines=[x.decode('ascii') for x in f if x.split()[-1:]==[b'@t004.rua.final.1217']]
    a=json.loads(call(18090,'/health'))
    b=json.loads(call(18300,'/health'))
    print(json.dumps([lines,a.get('model'),a.get('ready'),b.get('ok')]))
else:
    port,path={'find':(18090,'/v1/chat/completions'),'image':(18300,'/image'),'segment':(18300,'/segment')}[mode]
    sys.stdout.buffer.write(call(port,path,sys.stdin.buffer.read()))
'''
def remote(kind,body=None):
    require(kind in ('pre','find','image','segment'),'mode')
    payload=b'' if body is None else json.dumps(body,allow_nan=False,separators=(',',':')).encode()
    cmd='python3 -I -B -c '+shlex.quote(BRIDGE)+' '+kind
    r=subprocess.run(v.ssh_args()+[cmd],input=payload,capture_output=True,timeout=190 if body else 25)
    require(r.returncode==0 and 0<len(r.stdout)<=12000000,kind+' SSH/HTTP failure')
    if body is not None:write(kind+'.json',r.stdout)
    return strict_json(r.stdout)
def pre():
    lines,model,ready,ok=remote('pre')
    require(not v.listener(''.join(lines).encode()) and not lines,'RUA1 detected, direct stopped')
    require((model,ready,ok)==(MODEL,True,True),'model health')
def write(name,data):
    with (DIR/name).open('xb') as f:f.write(data)
def event(stage,**fields):
    row=dict(time=dp.stamp(),stage=stage,**fields)
    with (DIR/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')
    print(stage,flush=True)
def grid(rgb):
    canvas=rgb.copy()
    for i in range(0,640,80):canvas[:,i]=(255,255,0)
    for j in range(0,480,80):canvas[j,:]=(255,255,0)
    g=cv2.addWeighted(rgb,.65,canvas,.35,0)
    def mark(value,x,y):
        font=cv2.FONT_HERSHEY_SIMPLEX
        (w,h),base=cv2.getTextSize(str(value),font,.4,1)
        x=max(0,min(x,639-w));y=max(h+1,min(y,479-base))
        cv2.rectangle(g,(x-1,y-h-1),(x+w+1,y+base),(0,0,0),-1)
        cv2.putText(g,str(value),(x,y),font,.4,(255,255,255),1,cv2.LINE_AA)
    for i in range(0,640,80):
        for y in (11,477):mark(i,i+2,y)
    for j in range(0,480,80):
        for x in (2,610):mark(j,x,j-2)
    ok,b=cv2.imencode('.jpg',g[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
    require(ok,'JPEG')
    return b.tobytes()
def b64(b):return base64.b64encode(b).decode('ascii')
def request(jpg):
    sysmsg=('You are Fast-RUA. Use the python function exactly once for a visual grounding task. '
            'The only valid code is robot.find("wrist", at=(u,v)) with one pair of integer pixel coordinates. '
            'If the target is unclear or cropped say stuck. No other code, markdown, text or JSON answers.')
    prompt=('In this wrist image, locate the complete PINK small drone at lower right, ignoring the smaller blue drone at left. Click strictly inside the solid central body strip '
            'between the two pairs of propellers. Avoid holes, propeller blades, grilles, fixtures and gripper fingers. '
            'Read the yellow grid in original 640x480 pixels from the edge labels, spacing 80. '
            'u increases right from 0 to 639, v down from 0 to 479. Use one robot.find call or stuck.')
    tool=dict(type='function',function=dict(name='python',description='Return the single visual grounding expression.',
              parameters=dict(type='object',properties={'code':{'type':'string'}},required=['code'],additionalProperties=False)))
    content=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+b64(jpg)}},{'type':'text','text':prompt}]
    return dict(model=MODEL,temperature=0,seed=42,stream=False,tools=[tool],tool_choice='auto',
                messages=[dict(role='system',content=sysmsg),dict(role='user',content=content)])
def parse(answer):
    require(answer.get('model')==MODEL,'model')
    choice,=answer['choices']
    msg=choice['message']
    require(msg.get('role')=='assistant' and not msg.get('function_call'),'unexpected reply')
    require(choice.get('finish_reason') in ('tool_calls','stop') and not msg.get('refusal') and
            not (msg.get('content') or '').strip(),'not a unique tool response')
    tool,=msg['tool_calls']
    fn=tool['function']
    require(tool['type']=='function' and fn['name']=='python','tool')
    args=strict_json(fn['arguments']) if isinstance(fn['arguments'],str) else fn['arguments']
    require(set(args)=={'code'} and type(args['code'])==str and len(args['code'])<=200,'arguments')
    node=ast.parse(args['code'].strip(),mode='eval').body
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
        require(node.func.id=='print' and not node.keywords and len(node.args)==1,'display wrapper')
        node=node.args[0]
    require(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='find'
            and isinstance(node.func.value,ast.Name) and node.func.value.id=='robot','function')
    cam,=node.args
    at,=node.keywords
    require(isinstance(cam,ast.Constant) and cam.value=='wrist' and at.arg=='at' and isinstance(at.value,ast.Tuple),'wrist')
    uv=[t.value for t in at.value.elts if isinstance(t,ast.Constant) and type(t.value) is int]
    require(len(at.value.elts)==len(uv)==2 and 0<=uv[0]<640 and 0<=uv[1]<480,'pixel')
    return uv
def decode(item):
    score=item['score']
    require(type(score) in (int,float) and math.isfinite(score) and 0<=score<=1,'score')
    png=base64.b64decode(item['png_b64'],validate=True)
    require(png.startswith(b'\x89PNG\r\n\x1a\n') and png[16:24]==b'\0\0\x02\x80\0\0\x01\xe0','mask shape')
    m=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_GRAYSCALE)
    require(m is not None and m.shape==(480,640),'mask')
    mask=m>0
    require(type(item['area'])==int and 0<item['area']==int(mask.sum()),'area')
    return png,mask
def review(rgb,mask,uv,gate):
    src=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    out=src.copy()
    out[mask]=np.rint(.7*src[mask]+.3*np.array([225,190,0])).astype(np.uint8)
    curves,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out,curves,-1,(255,230,0),2)
    cv2.drawMarker(out,tuple(uv),(0,0,255),cv2.MARKER_CROSS,19,2)
    if gate['pixel'] is not None:cv2.circle(out,tuple(gate['pixel']),8,(0,255,0),2)
    ok,buf=cv2.imencode('.png',np.hstack((src,out)))
    require(ok,'review')
    write('review.png',buf.tobytes())
def infer(info,parts,frame):
    import vision
    rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer(parts[frame+'/rgb.png'],np.uint8),1),cv2.COLOR_BGR2RGB)
    rgb=np.ascontiguousarray(rgb,dtype=np.uint8)
    require(rgb.shape==(480,640,3),'RGB')
    z=np.load(io.BytesIO(parts[frame+'/aligned_z16.npy']),allow_pickle=False).astype(np.float32)*info['depth_scale_m']
    k=np.array(info['color']['K'],float)
    jpg=grid(rgb)
    write('grid.jpg',jpg)
    event('find_sent',model=MODEL)
    ans=remote('find',request(jpg))
    uv=parse(ans)
    event('unique_find')
    raw=rgb.tobytes()
    expected=digest(b'480x640:'+raw)
    res=remote('image',dict(shape=[480,640],rgb_b64=b64(raw)))
    require(res['image_id']==expected,'image ID')
    event('image_id_verified')
    items=remote('segment',dict(image_id=expected,points=[uv],labels=[1],max_masks=8,min_score=0.0))['masks']
    require(type(items)==list and 0<len(items)<=8,'no valid masks')
    png,mask=decode(items[0])
    write('mask.png',png)
    event('mask_verified',count=len(items),score=items[0]['score'],area=items[0]['area'],sha256=digest(png))
    gate=vision.evaluate(rgb,z,k,mask,uv)
    write('v2.json',json.dumps(gate,allow_nan=False).encode())
    review(rgb,mask,uv,gate)
    event('complete',code=gate['code'],reasons=gate['reasons'])
    print('T005_DIRECT_006',gate['code'],'未发控制指令。请保留结果，不重跑。')
def validate():
    c,_,cap=v.modules()
    q,t,pin=read_pose(POSE)
    require(pin==POSE_SHA and c.TARGET=='frame_00','observation')
    return c,cap,q,t
def run(c,cap,q,t):
    import pyrealsense2 as rs
    with v.color_lock():
        devices=[d for d in rs.context().query_devices() if d.get_info(rs.camera_info.name).lower().split()[-1:]==['d435i']]
        require(len(devices)==1,'D435i')
        serial=devices[0].get_info(rs.camera_info.serial_number)
        v.camera_id(serial)
        del devices
        before=v.snapshot(q,t)
        start=dict(start_ns=time.monotonic_ns(),utc=dp.stamp())
        event('static_before',batches=before['receive_batches'])
        where=DIR/'capture'
        cap.capture(where,serial)
        after=v.snapshot(q,t)
    require(close(before['tl_cur_pos'],after['tl_cur_pos']) and dp.delta(before['jt_cur_pos'],after['jt_cur_pos'])<=.1,'pose change')
    pin=digest(local_file(where/'session.json'))
    info,parts=c.batch(where,pin,serial,'site')
    require(dt.datetime.fromisoformat(start['utc'])<=dt.datetime.fromisoformat(info['frames'][0]['host_utc'])<=dt.datetime.fromisoformat(after['utc']),'clock')
    event('static_after',batches=after['receive_batches'],batch=pin)
    yes('仅首帧 RGB 直发 Spark 的 9B 和 SAM3 做一次静止识别，深度与点位留本机','SPARK')
    v.fresh(start)
    infer(info,parts,c.TARGET)
def main():
    dependencies=validate()
    if sys.argv[1:]==[]:
        print('T005_DIRECT local check OK. No network, capture or motion.');return 0
    require(sys.argv[1:]==['--once'],'only --once')
    front()
    with exclusive():
        require(DIR.parent.resolve()==DIR.parent and set(DIR.parent.iterdir())=={DIR.parent/'T005_DIRECT_004'},'session already exists')
        yes('006 仅限右下粉色无人机。请先完成调光，确认机械臂、手、工件静止且其他相机程序已关闭','LIGHT OK')
        pre()
        DIR.mkdir(exist_ok=False)
        event('start',script=digest(local_file(Path(__file__).resolve())),mode='T005_DIRECT_006',light_confirmed=True)
        try:run(*dependencies)
        except (Exception,KeyboardInterrupt) as ex:
            import traceback
            tb=traceback.extract_tb(ex.__traceback__)[-1]
            event('stopped',error=type(ex).__name__,file=Path(tb.filename).name,line=tb.lineno)
            print('已停止，请勿重复运行。');return 2
    return 0
if __name__=='__main__':raise SystemExit(main())
