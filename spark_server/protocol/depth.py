"""Mask-constrained optical-axis depth. Never synthesize an unobserved XYZ."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import cv2

@dataclass(frozen=True)
class Settings:
    """Immutable pixel and metric parameters of the offline comparison."""
    radii:tuple[int,...]=(8,16,24,32)
    erode:int=2
    support:int=12
    mass:float=.75
    tolerance:float=.010
    max_mad:float=.005
    near:float=.02
    far:float=8.
    baseline_range:float=.02
    center_radius:int=2
    seed:int=42
    proxy_limit:int=100

CFG=Settings()

def valid(z:np.ndarray)->np.ndarray:
    """Return the optical Z range test, excluding holes and nonfinite values."""
    return np.isfinite(z)&(z>CFG.near)&(z<CFG.far)

def baseline(z:np.ndarray,u:int,v:int)->tuple[int,float|None]:
    """Reconstruct the earlier 5 by 5 valid-depth median."""
    r=CFG.center_radius
    w=z[max(v-r,0):v+r+1,max(0,u-r):u+r+1]
    good=w[valid(w)]
    n=len(good)
    if valid(z[v,u]):
        good=good[np.abs(good-z[v,u])<=CFG.baseline_range]
    return n,float(np.median(good)) if good.size else None

def locate(z:np.ndarray,mask:np.ndarray,uv:tuple[int,int],k:np.ndarray)->dict[str,Any]:
    """Find an observed representative of one supported local surface.

    Args:
        z: Aligned optical Z in metres.
        mask: Top SAM component candidates, boolean.
        uv: Original RGB pixel, horizontal then vertical.
        k: Pinhole intrinsics for this frame.

    Returns:
        Rejection or a measured pixel and its own camera XYZ, never a pose.
    """
    u,v=uv
    if (z.ndim!=2 or mask.shape!=z.shape or mask.dtype!=bool or not (0<=u<z.shape[1] and 0<=v<z.shape[0])
        or k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0
        or not np.allclose(k[2],[0,0,1]) or k[0,1]!=0 or k[1,0]!=0):
        raise ValueError('invalid image geometry')
    n,old=baseline(z,u,v)
    good=valid(z)
    row=dict(click=[u,v],window_count=n,baseline_m=old,mask_px=int(mask.sum()),
             valid_px=int((mask&good).sum()),rings=[],xyz_m=None,selected=None,release=False)
    if not mask[v,u]:
        return dict(row,reason='CLICK_OUTSIDE')
    if not row['valid_px']:
        return dict(row,reason='EMPTY_MASK_DEPTH')
    _,labels=cv2.connectedComponents(mask.astype('uint8'),connectivity=8)
    component=(labels==labels[v,u]).astype('uint8')
    kernel=np.ones((CFG.erode*2+1,)*2,'uint8')
    core=cv2.erode(component,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    y,x=np.where(core&good)
    r=np.hypot(x-u,y-v)
    row['nearest_px']=float(r.min()) if len(r) else None
    candidates=[]
    for radius in CFG.radii:
        ids=np.where(r<=radius)[0]
        if len(ids)<CFG.support:
            continue
        depth=z[y[ids],x[ids]].astype(float)
        med=float(np.median(depth))
        diff=np.abs(depth-med)
        mad=float(np.median(diff))
        group=diff<=CFG.tolerance
        mass=float(group.mean())
        ok=mass>=CFG.mass and mad<=CFG.max_mad
        ring=dict(radius=radius,n=len(ids),z_m=med,mad_m=mad,mass=mass,ok=ok)
        row['rings'].append(ring)
        if ok:
            candidates.append((ring,ids[group]))
    if not candidates:
        return dict(row,reason='AMBIGUOUS' if row['rings'] else 'SPARSE')
    # A tiny island in a hole can belong to the surface behind the object.
    # Require agreement with the outermost supported consensus if it exists.
    anchor=candidates[-1][0]['z_m']
    chosen,ids=next((a,i) for a,i in candidates if abs(a['z_m']-anchor)<=CFG.tolerance)
    residual=np.abs(z[y[ids],x[ids]]-chosen['z_m'])
    j=ids[np.lexsort((r[ids],residual))[0]]
    a,b=int(x[j]),int(y[j])
    d=float(z[b,a])
    xyz=[float((a-k[0,2])*d/k[0,0]),float((b-k[1,2])*d/k[1,1]),d]
    conflict=any(abs(m['z_m']-anchor)>CFG.tolerance for m,_ in candidates)
    return dict(row,reason='SURFACE_REVIEW' if conflict else 'OBSERVED',selected=[a,b],
                offset_px=float(r[j]),xyz_m=xyz,consensus=chosen,competing_depth=conflict)

def proxy(z:np.ndarray,mask:np.ndarray,k:np.ndarray)->dict[str,Any]:
    """Hide 5x5 windows at observed points and compare to withheld sensor Z."""
    core=cv2.erode(mask.astype('uint8'),np.ones((5,5),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    candidates=np.argwhere((core>0)&valid(z))
    rng=np.random.default_rng(CFG.seed)
    sample=rng.permutation(candidates)[:CFG.proxy_limit]
    errors=[]
    audit=[]
    for v,u in sample.tolist():
        hidden=z.copy()
        hidden[v-2:v+3,u-2:u+3]=np.nan
        result=locate(hidden,mask,(u,v),k)
        assert result['baseline_m'] is None
        delta=None
        if result['xyz_m'] is not None:
            delta=1000*abs(result['xyz_m'][2]-float(z[v,u]))
            errors.append(delta)
        audit.append([u,v,result['reason'],delta])
    return dict(n=len(sample),returned=len(errors),abs_mm_p50_p95_max=np.percentile(errors,[50,95,100]).tolist()
                if errors else None,points=audit)
