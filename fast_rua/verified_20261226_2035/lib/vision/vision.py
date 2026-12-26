"""Offline image-space evidence and fail-closed surface selection."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from depth import valid,baseline
from evidence import Frame,digest

ROOT=Path(__file__).resolve().parent
Row=dict[str,Any]

@dataclass(frozen=True)
class Policy:
    """Development heuristics in normalized image coordinates and metres."""
    area:tuple[float,float]=(.06,.36)
    region:tuple[float,float,float,float]=(.30,.80,.25,.75)
    z_bounds:tuple[float,float]=(.20,.40)
    edge_count:int=5
    core_fraction:float=.08
    radii:tuple[int,...]=(8,16,24,32)
    support:int=12
    band:float=.010
    mad:float=.005
    mass:float=.75
    patch:int=4
    min_luma:int=40
    min_chroma:int=12
    dark_seed_ratio:float=.50
    contrast_ratio:float=.85
    pixel_limit:float=2.83

P=Policy()
LABELS={'NO_MASK':'未返回分割','OUTSIDE':'首点不在掩码内','AREA':'主体面积或厚度异常',
        'CROP':'主体触边截断','EMPTY':'圆心窗口深度为空','CONFLICT':'支持不足或存在深度冲突',
        'PRIOR':'偏离固定工位范围','GRID':'疑似格栅或夹具','OK':'视觉候选'}

def trial(f:Frame)->tuple[dict[str,Any],np.ndarray]:
    """Read one result from the locked single Spark prompt run."""
    p=ROOT/'trial'
    assert digest(p/'lock.json')=='1da3bd1635eae02415fc4d0f33645db2763de376600056ad7ad363de0846c159'
    lock=json.loads((p/'lock.json').read_bytes())
    d=p/f.tag
    assert lock[f.tag+'/receipt.json']==digest(d/'receipt.json')
    r=json.loads((d/'receipt.json').read_bytes())
    result,=(d/'harness').glob('*/result.json')
    assert r['rgb']==digest(f.rgb) and r['result']==digest(result) and not r['release'] and not r['refused']
    point=r['point']
    assert digest(d/'mask.png')==point['mask_sha256']==lock[f.tag+'/mask.png']
    mask=cv2.imread(str(d/'mask.png'),0)>0
    assert mask.sum()==point['area_px'] and point['status']=='mask_returned'
    return point,mask

def inscribed(mask:np.ndarray,point:tuple[int,int])->tuple[np.ndarray,list[int],float]|None:
    """Return the Euclidean pole of the clicked component with a zero image boundary."""
    u,v=point
    h,w=mask.shape
    if not (0<=u<w and 0<=v<h and mask[v,u]):
        return None
    _,ids=cv2.connectedComponents(mask.astype('uint8'),connectivity=8)
    component=ids==ids[v,u]
    dist=cv2.distanceTransform(np.pad(component.astype('uint8'),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    y,x=np.unravel_index(dist.argmax(),dist.shape)
    return component,[int(x),int(y)],float(dist[y,x])

def _texture(rgb:np.ndarray,gray:np.ndarray,x:int,y:int)->tuple[float,float,float]:
    a=P.patch
    patch=gray[max(0,y-a):y+a+1,max(0,x-a):x+a+1]
    lo,med,hi=np.percentile(patch,[10,50,90])
    colors=np.median(rgb[max(0,y-a):y+a+1,max(0,x-a):x+a+1],axis=(0,1))
    return float(med),float(hi-lo),float(colors[1]-colors[0])

def _support(z:np.ndarray,c:np.ndarray,center:list[int])->tuple[list[Row],list[int]|None,str|None]:
    x,y=center
    inside=valid(z)&c
    v,u=np.where(inside)
    radius=np.hypot(u-x,v-y)
    rings=[]
    for length in P.radii:
        values=z[v[radius<=length],u[radius<=length]].astype(float)
        if len(values)<P.support:
            continue
        median=float(np.median(values))
        residual=np.abs(values-median)
        mass=float(np.mean(residual<=P.band))
        mad=float(np.median(residual))
        rings.append(dict(r=length,n=len(values),median=median,mad=mad,mass=mass,ok=mass>=P.mass and mad<=P.mad))
    near=(np.abs(u-x)<=2)&(np.abs(v-y)<=2)&(radius<=P.pixel_limit)
    if not near.any():
        return rings,None,'EMPTY'
    if len(rings)<2 or not all(r['ok'] for r in rings) or np.ptp([r['median'] for r in rings])>P.band:
        return rings,None,'CONFLICT'
    deviation=np.abs(z[v,u]-rings[0]['median'])
    close=np.flatnonzero(near&(deviation<=P.band))
    if not len(close):
        return rings,None,'CONFLICT'
    i=close[np.lexsort((deviation[close],radius[close]))[0]]
    return rings,[int(u[i]),int(v[i])],None

def evaluate(rgb:np.ndarray,z:np.ndarray,k:np.ndarray,mask:np.ndarray,point:list[int])->Row:
    """Evaluate a generic frame with no frame identity or per-image lookup."""
    if (mask.dtype!=bool or mask.shape!=z.shape or rgb.shape!=(*z.shape,3) or not np.isfinite(k).all()
        or k.shape!=(3,3) or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1])
        or k[0,1]!=0 or k[1,0]!=0 or len(point)!=2 or any(type(i)!=int for i in point)):
        raise ValueError('invalid geometry')
    h,w=z.shape
    u,v=point
    result=inscribed(mask,(u,v))
    base=baseline(z,u,v) if 0<=u<w and 0<=v<h else (0,None)
    out:Row=dict(seed=point,first_n=base[0],first_m=base[1],circle=None,pixel=None,
                 center_n=0,center_raw=False,xyz=None,area=0,rings=[],reasons=[],code='OK')
    if result is None:
        why='OUTSIDE' if mask.any() else 'NO_MASK'
        return dict(out,reasons=[why],code=why)
    component,center,r=result
    x,y=center
    area=float(component.mean())
    reasons=out['reasons']
    out.update(area=area,circle=[x,y,r],center_raw=bool(valid(z[y,x])))
    edge=np.count_nonzero(component[[0,-1],:])+np.count_nonzero(component[1:-1,[0,-1]])
    if edge>=P.edge_count:
        reasons.append('CROP')
    if not P.area[0]<=area<=P.area[1] or r<P.core_fraction*min(w,h):
        reasons.append('AREA')
    left,right,top,bottom=P.region
    if not (left<=x/w<=right and top<=y/h<=bottom):
        reasons.append('PRIOR')
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    ref=float(np.median(gray[component]))
    seed_med=_texture(rgb,gray,u,v)[0]
    rings,pixel,err=_support(z,component,center)
    out.update(rings=rings,center_n=int((valid(z)&component)[max(y-2,0):y+3,max(x-2,0):x+3].sum()))
    if err:
        reasons.append(err)
    if pixel:
        a,b=pixel
        lum,contrast,chroma=_texture(rgb,gray,a,b)
        out.update(luma=lum,contrast=contrast,chroma=chroma,probe=pixel)
        if not P.z_bounds[0]<=z[b,a]<=P.z_bounds[1]:
            if 'PRIOR' not in reasons:
                reasons.append('PRIOR')
        if (lum<P.min_luma or chroma<P.min_chroma or contrast>P.contrast_ratio*lum
                or seed_med<P.dark_seed_ratio*ref):
            reasons.append('GRID')
    if reasons:
        out['code']=reasons[0]
    elif pixel:
        a,b=pixel
        d=float(z[b,a])
        out.update(pixel=pixel,xyz=[float((a-k[0,2])*d/k[0,0]),float((b-k[1,2])*d/k[1,1]),d])
        assert bool(component[b,a]) and bool(valid(z[b,a]))
    return out
