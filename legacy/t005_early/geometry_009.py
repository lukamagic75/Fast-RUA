"""New static site batch only. Physical grasp offsets and tool-centre registration unknown."""
import io,json
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from dump_pose import require,local_file,digest,strict_json
RECIPE='5d3829cbff71d9f9ee92243587344788da15171b29ec373b5c90b8cc7905d9f6'
def base_estimate(cam,pose,E):
    require(pose['tool']==pose['user']==0,'frames')
    tcp=np.array(pose['tcp_mm_deg'],float)
    require(tcp.shape==(6,) and np.isfinite(tcp).all(),'TCP')
    R=Rotation.from_euler('xyz',tcp[3:],degrees=True).as_matrix()
    return tcp[:3]/1000+R@(E[:3,:3]@cam+E[:3,3]),R@E[:3,:3]
def solve(info,parts,mask,gate,context,recipe):
    require(gate['code']=='OK' and gate['reasons']==[] and gate['xyz'] is not None,'V2 refused')
    require(mask is not None and mask.dtype==bool and mask.shape==(480,640) and mask.any(),'mask')
    seed=gate['seed'];pole=gate['pixel']
    require(pole==gate['circle'][:2],'no replacement pixel')
    require(all(len(c)==2 and all(type(x)is int for x in c) and 320<c[0]<640 and 240<c[1]<480 and mask[c[1],c[0]] for c in (seed,pole)),'wrong target region')
    require(not np.any(mask[[0,-1]]) and not np.any(mask[:,[0,-1]]),'clipped')
    rgb=[];z=[]
    for f in info['frames']:
        n=f['id']+'/'
        rgb.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(parts[n+'rgb.png'],np.uint8),1),cv2.COLOR_BGR2RGB))
        z.append(np.load(io.BytesIO(parts[n+'aligned_z16.npy']),allow_pickle=False)*info['depth_scale_m'])
    z=np.stack(z)
    require(z.shape==(3,480,640),'frames')
    require(info['color']['K']==info['aligned']['K'] and not any(info['color']['coeffs']),'aligned K')
    K=np.array(info['color']['K'],float);inv=np.linalg.inv(K)
    E=np.asarray(recipe['camera_in_tool_m'],float)
    require(E.shape==(4,4) and np.allclose(E[3],[0,0,0,1]) and np.allclose(E[:3,:3].T@E[:3,:3],np.eye(3)) and np.isclose(np.linalg.det(E[:3,:3]),1),'camera transform')
    _,ids=cv2.connectedComponents(mask.astype('uint8'))
    obj=ids==ids[seed[1],seed[0]]
    require(obj[pole[1],pole[0]],'disconnected')
    x,y,w,h=cv2.boundingRect(obj.astype('uint8'))
    require(x+w/2>320 and y+h/2>240 and .55<w/h<1.3,'shape or target')
    def edges(im):
        gray=cv2.cvtColor(cv2.medianBlur(im,3),cv2.COLOR_RGB2GRAY)
        pts=[]
        for u in range(x+int(.17*w),x+int(.83*w)):
            mid=int(y+.468*h+.067*(u-x-w*.5))
            vals=gray[mid-40:mid+41,u]
            if len(vals)!=81 or vals[40]<=111:continue
            ix=np.flatnonzero(vals<=111)
            if not (np.any(ix<40) and np.any(ix>40)):continue
            top=mid+max(ix[ix<40])-39;bot=mid+min(ix[ix>40])-41
            if 36<=bot-top<=61:pts.append([u,top,bot])
        p=np.asarray(pts);require(len(p)>50,'strip not resolved')
        def fit(q):
            keep=np.ones(len(p),bool)
            for _ in range(4):
                require(keep.sum()>35,'edge support')
                slope,inter=np.polyfit(p[keep,0],q[keep],1)
                keep=np.abs(q-slope*p[:,0]-inter)<3
            require(keep.sum()>35,'edge support')
            return [slope,inter]
        return np.array([fit(p[:,1]),fit(p[:,2])])
    lines=np.array([edges(im) for im in rgb])
    edge=np.median(lines,axis=0)
    mid=edge.mean(axis=0)
    yy,xx=np.indices(mask.shape)
    strip=obj.copy()
    for upper,lower in lines:
        strip&=(yy>np.polyval(upper,xx)+3)&(yy<np.polyval(lower,xx)-3)
    valid=((z>.20)&(z<.40)).all(0)&(np.ptp(z,axis=0)<=.0021)
    check=np.zeros_like(obj)
    for u,v in np.rint(np.linspace(seed,pole,max(abs(seed[0]-pole[0]),abs(seed[1]-pole[1]))+1)).astype(int):
        check[v-2:v+3,u-2:u+3]=True
    require((strip&valid)[check].all(),'body-only continuity unavailable')
    band=strip&valid&(xx>x+.22*w)&(xx<x+.78*w)&(yy>np.polyval(edge[0],xx)+10)&(yy<np.polyval(edge[1],xx)-10)
    require(band.sum()>300,'body depth')
    v,u=np.nonzero(band)
    rays=(inv@np.stack([u,v,np.ones_like(u)])).T
    def fitplane(zz):
        rr=zz[band];good=np.ones(len(rr),bool)
        for _ in range(4):
            require(good.mean()>.75,'multiple surfaces')
            plane=np.linalg.lstsq(rays[good],1/rr[good],rcond=None)[0]
            err=np.abs(1/(rays@plane)-rr)
            good=err<.0025
        require(good.mean()>.75,'plane')
        return plane,float(np.percentile(err,95)*1000)
    planes=[fitplane(frame) for frame in z]
    def axis(p):
        pts=[]
        for u in (x+.25*w,x+.75*w):
            ray=inv@[u,np.polyval(mid,u),1]
            pts.append(ray/(ray@p))
        vec=pts[1]-pts[0]
        return vec/np.linalg.norm(vec)
    pc=np.array([(inv@[*pole,1])*f[pole[1],pole[0]] for f in z])
    require(np.allclose(pc[0],gate['xyz'],rtol=0,atol=1e-7),'reprojection')
    entry=context['frames'][0]['color']
    require(entry['before']<entry['after'] and entry['left']['receive_ns']<=entry['time_ns']<entry['right']['receive_ns'],'exposure not bracketed')
    pleft,Rleft=base_estimate(pc[0],entry['left'],E)
    pright,Rright=base_estimate(pc[0],entry['right'],E)
    require(np.linalg.norm(pleft-pright)<.001,'bracket drift')
    chosen='left' if entry['age_ns']<=entry['lead_ns'] else 'right'
    base,R=base_estimate(pc[0],entry[chosen],E)
    direction=axis(planes[0][0])
    result=dict(mode='STATIC_DIAGNOSTIC_ONLY',motion_allowed=False,object_origin=None,closure_center=None,flange_target=None,
                object_RPY=None,handeye_verified=False,identity='lower-right geometry only; human image review required',
                estimate='based on configured camera_in_tool_m; tool calibration unverified',
                camera_surface_m=pc.tolist(),nominal_base_surface_m=base.tolist(),verified_base_surface_m=None,
                source=chosen,feedback_sequence=entry[chosen]['sequence'],bracket_disagreement_mm=float(np.linalg.norm(pleft-pright)*1000),
                camera_strip_axis_unsigned=direction.tolist(),nominal_base_strip_axis_unsigned=(R@direction).tolist(),
                axis_ambiguity_deg=180,angle_image_deg=float(np.degrees(np.arctan(mid[0]))),
                plane_p95_mm=[e for p,e in planes],strip_n=int(check.sum()),
                temporal_max_mm=float(np.ptp(z[:,check],axis=0).max()*1000),
                color_GR=[float(np.median(im[pole[1]-4:pole[1]+5,pole[0]-4:pole[0]+5,1])-np.median(im[pole[1]-4:pole[1]+5,pole[0]-4:pole[0]+5,0])) for im in rgb])
    return result
