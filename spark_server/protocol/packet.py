"""Pinned three-frame RGB-D transfer, no camera or controller imports."""
from __future__ import annotations
import hashlib, io, json, zipfile
from pathlib import Path
from typing import Any
import cv2
import numpy as np

ARCHIVE="a7d2985e304f416152a7d617c4253e0ce6e189bbf9d0ad8796532a94e94c3335"
FRAMES=tuple(f"frame_{i:02d}" for i in range(3))
PARTS=("rgb.png","aligned_z16.npy","raw_z16.npy")
FILES=("session.json",*(f"{frame}/{part}" for frame in FRAMES for part in PARTS))
LIMIT=8*1024**2
SAFE=dict(refuse_live=True,allow_motion=False,motion_authorized=False,release=False,
          base_xyz=None,motion_write_count=0)

def need(ok:bool,reason:str)->None:
    """Reject missing evidence even under optimized Python."""
    if not ok:
        raise ValueError(reason)

def sha(data:bytes)->str:
    """Hash the original bytes without re-encoding."""
    return hashlib.sha256(data).hexdigest()

def encode(obj:Any)->bytes:
    """Serialize finite evidence in UTF-8."""
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()

def pack(parts:dict[str,bytes])->bytes:
    """Create a reproducible stored ZIP so each endpoint can reconstruct its digest."""
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for key,data in sorted(parts.items()):
            info=zipfile.ZipInfo(key)
            info.create_system=3
            z.writestr(info,data)
    return out.getvalue()

def unpack(data:bytes,allowed:tuple[str,...])->dict[str,bytes]:
    """Bound all member sizes and names before reading into memory."""
    need(0<len(data)<=LIMIT,'size')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names=z.namelist()
        need(len(names)==len(set(names)) and set(names)<=set(allowed),'members')
        need(sum(i.file_size for i in z.infolist())<=LIMIT and all(
            i.compress_type==zipfile.ZIP_STORED and i.file_size<1500000 for i in z.infolist()),'encoding')
        return {k:z.read(k) for k in names}

def read(root:Path)->dict[str,bytes]:
    """Read named regular files only, excluding all unrelated local data."""
    parts={}
    for k in FILES:
        p=root/k
        need(p.resolve()==root.resolve()/k and p.is_file() and p.stat().st_size<1500000,'input file')
        parts[k]=p.read_bytes()
    return parts

def validate(parts:dict[str,bytes],pin:str)->dict:
    """Validate session, clocks, geometry, stream encodings and nine member hashes."""
    need(set(parts)==set(FILES) and sha(parts['session.json'])==pin,'session pin')
    info=json.loads(parts['session.json'])
    need(info['allow_motion'] is False and info['alignment']=='align_depth_to_color'
         and info['usb'].startswith('3.') and 0<info['depth_scale_m']<1,'profile')
    for kind in ('color','depth','aligned'):
        st=info[kind]
        k=np.array(st['K'],dtype=float)
        need(st['image_size']==[640,480] and st['fps']==30 and st['format']==(
             'format.bgr8' if kind=='color' else 'format.z16'),'stream')
        need(k.shape==(3,3) and np.isfinite(k).all() and min(k[0,0],k[1,1])>0
             and np.array_equal(k[2],[0,0,1]),'intrinsics')
    need(info['aligned']['K']==info['color']['K'] and not any(info['color']['coeffs']),'alignment')
    need([r['id'] for r in info['frames']]==list(FRAMES),'frame count')
    last={}
    for r in info['frames']:
        for key in ('color','raw_depth','aligned'):
            v=r[key]
            need(v['number']>last.get(key,-1) and np.isfinite(v['timestamp_ms']) and v['domain'],'clock')
            last[key]=v['number']
        for name in PARTS:
            b=parts[r['id']+'/'+name]
            need(sha(b)==r['sha256'][name],'frame pin')
            if name=='rgb.png':
                need(b[:8]==b'\x89PNG\r\n\x1a\n' and b[16:24]==b'\0\0\x02\x80\0\0\x01\xe0','PNG')
                rgb=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
                need(rgb is not None and rgb.shape==(480,640,3) and rgb.dtype==np.uint8,'RGB')
            else:
                z=np.load(io.BytesIO(b),allow_pickle=False)
                need(z.shape==(480,640) and z.dtype==np.uint16,'Z16')
                if name=='aligned_z16.npy':
                    need(r['total']==z.size and r['nonzero']==np.count_nonzero(z),'depth count')
    return info
