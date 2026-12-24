"""Bounded SSH stdio worker. No daemon, device access or action output."""
from __future__ import annotations
import json,os,sys,time,random
from pathlib import Path
from typing import Any
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('FAST_RUA_ROOT','.'))
sys.path.insert(0,str(HERE))
from packet import ARCHIVE,SAFE,FILES,FRAMES,LIMIT,encode,need,pack,read,sha,unpack,validate
SITE=ROOT/'.scratch/rua_observation_20261215'
V2=ROOT/'.scratch/rua_demo_v2/trial/config.json'
RANDOM_SEED=42

def _setup()->tuple[Any,Any,dict]:
    need(sys.flags.isolated and __debug__ and Path.cwd()==ROOT and os.getenv('ALLOW_MOTION')=='0','isolation')
    need(sha((SITE/'rua_site.py').read_bytes())=='09c188a74a4d3c8ad35511e6dadbbdef15d1201dbe78cb8cc65319ad4986ae87','site')
    need(sha(V2.read_bytes())=='cf720bbb73ca545ba68411fb2181ea9f9e01e3403d032a0aef98b428346c22bf','prompt')
    sys.path.insert(0,str(SITE))
    import rua_site as site
    cfg=site._preflight()
    import static_wrist as sw
    sw.require_static()
    need(sw.CONFIG['step_limit']==0 and sw.CONFIG['first_pixel_only'] and sw.CONFIG['allow_motion'] is False,'static')
    need(sw.VLM=='http://127.0.0.1:18090/v1' and sw.SAM_URL=='http://127.0.0.1:18300','local')
    sw.PROMPT=json.loads(V2.read_bytes())['instruction']
    return site,sw,cfg

def _infer(sw:Any,views:list,root:Path,k:np.ndarray)->tuple[list,dict]:
    from vision import evaluate
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.environ['OPENAI_API_KEY']='local-only'
    with sw.httpx.Client(trust_env=False,timeout=10) as c:
        g=c.get('http://127.0.0.1:18090/').raise_for_status().json()
        need(g['ready'] and g['model']==sw.MODEL=='Fast-RUA-9B-SFT' and
             g['upstream']=='http://127.0.0.1:18080/v1/chat/completions','gateway')
        need(c.get(sw.SAM_URL+'/health').raise_for_status().json()['ok'],'SAM3')
    cfg=sw.CONFIG
    st=sw.Settings(api_base=sw.VLM,model=sw.MODEL,api_key_file='',sam3_url=sw.SAM_URL,ladder=False,
         responses=False,stream=False,max_turns=cfg['max_turns'],budget_s=cfg['budget_s'],nudges=cfg['nudges'],
         jpeg_quality=cfg['jpeg_quality'],images_max=12,images_low=8)
    rows=[]
    masks={}
    for v in views:
        t=time.perf_counter_ns()
        folder=root/v.frame_id
        folder.mkdir(mode=0o700)
        session=sw.StaticWrist(v,folder)
        ep=sw.Episode(session,st,folder/'harness')
        ep.run()
        result=ep.rec.dir/'result.json'
        record=json.loads(result.read_bytes())
        need(record['step']==record['step_limit']==0 and not session.refused,'observation only')
        p=session.point or {}
        status=p.get('status','no_point')
        gate=dict(code='NO_MASK',reasons=['NO_MASK'],xyz=None,pixel=None,circle=None)
        if status=='mask_returned':
            mask=(folder/'mask.png').read_bytes()
            need(sha(mask)==p['mask_sha256'],'mask')
            masks[v.frame_id+'/mask.png']=mask
            m=cv2.imdecode(np.frombuffer(mask,np.uint8),cv2.IMREAD_GRAYSCALE)>0
            need(int(m.sum())==p['area_px'],'mask area')
            gate=evaluate(v.image,v.depth,k,m,p['uv'])
        need((gate['code']=='OK')==(gate['xyz'] is not None),'gate')
        rows.append(dict(frame=v.frame_id,uv=p.get('uv'),status=status,mask_sha256=p.get('mask_sha256'),
            result_sha256=sha(result.read_bytes()),gate=gate,elapsed_ns=time.perf_counter_ns()-t))
    return rows,masks

def run(mode:str)->bytes:
    """Validate provenance, reconstruct the native tree and evaluate each first mask once."""
    site,sw,cfg=_setup()
    if mode=='fixture':
        parts=read(site.BASE/'live')
        validate(parts,ARCHIVE)
        return pack(parts)
    need(mode in ('archive','site'),'mode')
    data=sys.stdin.buffer.read(LIMIT+161)
    need(len(data)<=LIMIT+160 and len(data)>160,'size')
    nonce=data[:32].decode('ascii')
    need(len(bytes.fromhex(nonce))==16 and nonce.isalnum(),'nonce')
    pin=data[32:96].decode('ascii')
    request=data[96:160].decode('ascii')
    payload=data[160:]
    need(sha(payload)==request and (pin==ARCHIVE)==(mode=='archive'),'request pin')
    parts=unpack(payload,FILES)
    info=validate(parts,pin)
    root=HERE/'runs'/nonce
    root.mkdir(mode=0o700,parents=True)
    cap=root/'capture'
    for name,b in parts.items():
        dest=cap/name
        dest.parent.mkdir(mode=0o700,exist_ok=True,parents=True)
        dest.write_bytes(b)
    views=site._verify_session(cap,pin,cfg,archive=mode=='archive')
    need([v.frame_id for v in views]==list(FRAMES),'order')
    rows,masks=_infer(sw,views,root,np.asarray(info['color']['K']))
    need('pyrealsense2' not in sys.modules and 'mujoco' not in sys.modules,'device')
    summary=dict(**SAFE,nonce=nonce,mode=mode,input_sha256=request,session_sha256=pin,
                 model=sw.MODEL,prompt_sha256=sha(sw.PROMPT.encode()),frames=rows)
    b=encode(summary)
    (root/'result.json').write_bytes(b)
    reply=pack({'result.json':b,**masks})
    (root/'receipt.json').write_bytes(encode(dict(input_sha256=request,reply_sha256=sha(reply),
        result_sha256=sha(b),session_sha256=pin,nonce=nonce,**SAFE)))
    return reply

if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)!=2 or sys.argv[1] not in ('fixture','archive','site'):
        raise SystemExit('refuse_live')
    with os.fdopen(os.dup(1),'wb') as output:
        os.dup2(2,1)
        reply=run(sys.argv[1])
        output.write(sha(reply).encode()+reply)
