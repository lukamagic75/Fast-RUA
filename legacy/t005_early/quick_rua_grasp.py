DEFAULT_DELTA_Z_MM = 157.848  # P1 reference-derived starting value (mm)
import argparse, sys, time, json, math, os, importlib.util, xmlrpc.client, msvcrt
import numpy as np, p1_checkpoint as p1, arm_io as a, hand_io as h, dump_pose as dp
from dump_pose import require as check
P = dp.Path(os.environ.get('FR3C_RECIPE_PATH','config/robot_transfer_final.json'))
def log(event,**kw):
    with (run/'events.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps(dict(time=dp.stamp(),event=event,**kw),allow_nan=False)+'\n')
def save(name,obj): rua.write(name,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode())
def capture():
    import pyrealsense2 as rs
    with v.color_lock():
        cams=[d for d in rs.context().query_devices() if 'D435I' in d.get_info(rs.camera_info.name).upper()]
        check(len(cams)==1,'D435i 数量异常'); serial=cams[0].get_info(rs.camera_info.serial_number); v.camera_id(serial); c=rs.config(); c.enable_device(serial)
        for stream,fmt in [(rs.stream.color,rs.format.bgr8),(rs.stream.depth,rs.format.z16)]: c.enable_stream(stream,640,480,fmt,30)
        pipe=rs.pipeline(); profile=pipe.start(c)
        try:
            scale=profile.get_device().first_depth_sensor().get_depth_scale(); align=rs.align(rs.stream.color)
            for _ in range(30): pipe.wait_for_frames(5000)
            rx=dp.receiver()
            try:
                rx.start(); pre=p1.capture_sample(rx)
                for _ in range(2): pair=pipe.wait_for_frames(5000)
                mark=time.monotonic(); frames=align.process(pair); color,depth=frames.get_color_frame(),frames.get_depth_frame()
                check(color and depth and depth.get_frame_number()==pair.get_depth_frame().get_frame_number(),'缺帧')
                intr=color.profile.as_video_stream_profile().get_intrinsics()
                check(not any(intr.coeffs) and scale>0 and intr.fx>0 and intr.fy>0,'内参或深度比例异常')
                bgr=np.asanyarray(color.get_data()).copy(); z=np.asanyarray(depth.get_data()).copy(); post=p1.capture_sample(rx)
                check(rx.diagnostics()['application_payloads_sent']==0 and pre['receive_ns']<=mark*1e9<=post['receive_ns'] and mark*1e9-pre['receive_ns']<=200_000_000,'状态时序异常')
            finally: rx.close()
        finally: pipe.stop()
    check(bgr.shape==(480,640,3) and z.shape==(480,640) and z.dtype==np.uint16,'帧格式')
    rua.write('rgb.png',cv2.imencode('.png',bgr)[1].tobytes()); np.save(run/'aligned_z16.npy',z,allow_pickle=False)
    K=[[intr.fx,0,intr.ppx],[0,intr.fy,intr.ppy],[0,0,1]]; save('capture.json',dict(before=pre,after=post,K=K,scale=scale,monotonic=mark))
    check(dp.delta(pre['jt_cur_pos'],post['jt_cur_pos'])<=.05 and a.close(pre['tl_cur_pos'],post['tl_cur_pos'],.3,.3),'采集前后姿态变化')
    return pre,mark,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),z*scale,np.array(K)
def locate(cfg):
    rua.pre(); pre,stamp,rgb,z,K=capture(); uv=rua.parse(rua.remote('find',rua.request(rua.grid(rgb))))
    raw=rgb.tobytes(); key=dp.digest(b'480x640:'+raw); check(rua.remote('image',dict(shape=[480,640],rgb_b64=rua.b64(raw)))['image_id']==key,'图像不一致')
    masks=rua.remote('segment',dict(image_id=key,points=[uv],labels=[1],max_masks=8,min_score=0.0))['masks']
    png,m=rua.decode(masks[0]); rua.write('mask.png',png); rua.review(rgb,m,uv,{'pixel':None})
    u,w=uv; check(320<u<637 and 240<w<477 and m[w,u],'未命中右下目标')
    win=np.s_[w-2:w+3,u-2:u+3]; patch=z[win]; good=(patch>0)&(patch<8)
    check(0.06<=m.mean()<=0.36 and not any(edge.any() for edge in (m[0],m[-1],m[:,0],m[:,-1])),'目标掩码面积异常或截断')
    check(m[win].all() and good.sum()>=12 and good[2,2],'首点无有效实面深度'); depth=float(np.median(patch[good]))
    check(.20<=depth<=.40 and abs(z[w,u]-depth)<=.01 and np.ptp(patch[good])<=.01,'深度越界或表面冲突')
    pc=np.linalg.solve(K,[u,w,1])*depth*1000; E=np.asarray(cfg['camera_in_tool_m']); tcp=pre['tl_cur_pos']
    check(np.allclose(E[:3,:3],np.diag([-1,-1,1])) and np.allclose(1000*E[:3,3],[32.5,-80,0]),'手眼配置不符')
    pb=a.rotation(tcp).apply(E[:3,:3]@pc+1000*E[:3,3])+tcp[:3]
    save('surface.json',dict(pixel=uv,z_m=depth,camera_mm=pc.tolist(),base_mm=pb.tolist())); return pre,stamp,pb
PICK,PLACE,BACK='HMIRobotCatchAUVFromAGV','HMIRobotPutDownAUVIntoCurving','ChildCMDRobotRecenterTray'
def enter(text,token,poll):
    a.front(); quiet=time.monotonic()
    while time.monotonic()-quiet<.45:
        poll(); time.sleep(.01)
        if msvcrt.kbhit(): msvcrt.getwch(); quiet=time.monotonic()
    print(text+'。仅确认时按一次回车，其他键取消。',flush=True); check(not msvcrt.kbhit(),'输入过早，取消'); log('waiting',action=token)
    while not msvcrt.kbhit(): poll(); time.sleep(.01)
    check(msvcrt.getwch()=='\r','已取消'); time.sleep(.15); check(not msvcrt.kbhit(),'检测到连续输入，已取消'); poll()
def route(cfg,pre,stamp,qh,qg,box,fk,live,target,cycle=None):
    def space(z): return a.Space(cfg,box,z-cfg['motion']['tcp_tolerance_mm'],10)
    ops=cfg['operation']; arm=p1.SettlingArm(space(fk(qh)[2]),log); hand=h.Hand(log) if live and cycle is None else None
    oq,ot,pin=a.read_pose(rua.POSE)
    check(pin==rua.POSE_SHA and a.matches(pre,dict(jt_cur_pos=oq,tl_cur_pos=ot)),'新采集与记录的观察位不符')
    try:
        with arm:
            check(a.matches(arm.current,pre),'观察位变化'); start=arm.current; legs=[]; seq=[('预抓',qh),('接近',qg),('返回预抓',qh)]
            q=dp.vec(ops[PICK]['pos2']); ref=fk(q); n=max(1,math.ceil(math.dist(ref[:3],target[:3])/5.))
            for t in np.linspace(ref,target,n+1)[1:]: q=arm.ik(t.tolist(),q)
            check(dp.delta(q,qg)<=cfg['motion']['joint_tolerance_deg'],'参考逆解与抓取构型不符'); log('ik_continuity',samples=n,error_deg=dp.delta(q,qg))
            if dp.delta(qh,ops[PICK]['pos1'])>.01: seq.append(('AGV.pos1',ops[PICK]['pos1']))
            seq.extend((key+'.'+k,ops[key][k]) for key,k in [(PLACE,'pos1'),(PLACE,'pos2'),(PLACE,'pos1'),(BACK,'pos1'),(BACK,'pos2')])
            for label,q in seq:
                arm.space=space(min(start['tl_cur_pos'][2],fk(q)[2])); log('check_path',stage=label,z=arm.space.z)
                legs.append(arm.plan(start,label,'MoveJ',q,True)); start=legs[-1]['end']
            p1.check_fresh_plan(legs); log('plan_complete',count=len(legs)); print('关节和 TCP 采样通过。请现场核对全程净空。',flush=True)
        if cycle is not None: return cycle.execute(pre,stamp,legs,target)
        os.startfile(str(run/'review.png')); print('打点图',run/'review.png')
        if not live: return log('preview_complete',commanded_motion=0,hand_writes=0)
        def fresh(): check(0<=time.monotonic()-stamp<120,'识别过期，未授权继续')
        h.sources(); fresh(); enter('【1/4 预抓】确认打点、手眼、偏置、全程净空，手已张开且空载，人员在防护区外。仅到预抓位停稳。不用输入文字','HOVER',fresh)
        fresh(); arm=p1.SettlingArm(space(fk(qh)[2]),log)
        with arm:
            check(a.matches(arm.current,pre),'观察位变化'); check(a.matches(arm.current,legs[0]['start']),'起点变化'); arm.still(arm.current); fresh(); log('operator',action='HOVER')
            hand.connect(); hand.check(); arm.guard=hand.check; fresh(); arm.allowed=True; arm.run_leg(legs[0])
            def confirm(token,prompt):
                arm.require_idle(arm.current); arm.guard()
                enter(prompt+' 请留在防护区外，不用输入文字',token,lambda:(arm.latest(),arm.guard()))
                arm.require_idle(arm.current); arm.guard(); log('operator',action=token,method='Enter')
                return token
            p1.finish_fresh(arm,hand,legs,fresh,confirm)
    finally: hand.close() if hand is not None else None
def main(opt,cycle=None):
    global rua, v, cv2
    if opt.resume_from is not None: return p1.resume(opt,log)
    check(dp.digest((dp.ROOT/'rua_direct_006.py').read_bytes())=='69a17200be08112fe8d97efc83042b510c0475626806e9ae5a99a10516062d72','视觉接口已变化')
    import vision_link as v, rua_direct_006 as rua, cv2; rua.DIR=run
    cfg=a.recipe(); check(dp.digest(P.read_bytes())==a.P_PIN,'P 配方已变化'); cache={}
    src=h.BASE/'robot_transfer_final.py'; sys.dont_write_bytecode=True; cfg['motion']['joint_speed_percent']=10.
    check(dp.digest(src.read_bytes())=='ecc034735f7033643a98da1c1d4f6b5dd3177888ba69329c3cbd277b9433ff53','B 已变化')
    spec=importlib.util.spec_from_file_location('quick_B',src); B=importlib.util.module_from_spec(spec); sys.modules[spec.name]=B; spec.loader.exec_module(B)
    bot=B.CheckedRobot(None,cfg,xmlrpc.client.ServerProxy('http://'+os.environ.get('FR3C_HOST','<FR3C_ROBOT_IP>')+':20003',transport=B.OneShotTransport(3)))
    def fk(q):
        q=B.vector(q,6,'joint'); B.check_joints(q,cfg['limits'])
        if tuple(q) not in cache: cache[tuple(q)]=dp.vec(bot.call('GetForwardKin',q)[1:])
        return cache[tuple(q)]
    points={'initial_pose':fk(cfg['initial_pose']),**{n+'.'+k:fk(q) for n,op in cfg['operation'].items() for k,q in op.items() if q}}
    save('fk.json',points); ref=points[PICK+'.pos2']; allp=np.array(list(points.values()))[:,:3]
    box=[*map(float,allp.min(0)[:2]-150),min(t[2] for k,t in points.items() if k.endswith('.pos2') and k!=BACK+'.pos2')-15,*map(float,allp.max(0)+150)]
    print('FK 条目/去重',len(points),len(cache),'推算包络 Xmin Ymin Zmin Xmax Ymax Zmax',np.round(box,3),flush=True)
    if cycle is not None: cycle.begin(cfg,box,rua,v)
    pre,stamp,pb=locate(cfg); target=dp.vec([*(pb+[opt.dx_mm,opt.dy_mm,opt.delta_z_mm+opt.dz_mm]).tolist(),*ref[3:]])
    delta=(np.array(target[:3])-ref[:3]).tolist(); info=dict(reference=ref,target=target,delta_mm=delta,delta_z_mm=opt.delta_z_mm,top_mm=pb.tolist(),box_mm=box,options=vars(opt),ik=[])
    print('参考、目标、差值、偏置',ref,target,delta,opt.delta_z_mm,flush=True); check(abs(delta[0])<=120 and abs(delta[1])<=120 and abs(delta[2])<=80,'目标偏差超限')
    def ik(name,t):
        check(all(lo<=x<=hi for x,lo,hi in zip(t[:3],box[:3],box[3:])),name+' 超出包络')
        r=bot.rpc.GetInverseKin(0,dp.vec(t),-1); r=[r] if type(r) is int else r
        check(isinstance(r,(list,tuple)) and r and type(r[0]) is int,'逆解返回结构异常')
        q=dp.vec(r[1:]) if r[0]==0 else None
        ok=q is not None and all(lo<=j<=hi for j,(lo,hi) in zip(q,cfg['limits']['joint_deg'],strict=True))
        row=dict(stage=name,tcp=t,code=r[0],joint_deg=q,valid=ok); info['ik'].append(row); log('ik',**row)
        print(name,'GetInverseKin',r[0],'限位通过' if ok else '未通过',flush=True)
        check(r[0] in (0,112),f'{name} 逆解异常 {r[0]}')
        if ok: check(a.close(fk(q),t,1,1),name+' 逆解回算不符')
        return q if ok else None
    pos1=points[PICK+'.pos1']; candidate=[*(np.array(pos1[:3])+delta).tolist(),*pos1[3:]]
    qh=ik('预抓',candidate); fallback=qh is None; qh=qh or dp.vec(cfg['operation'][PICK]['pos1'])
    hover=fk(qh); qg=ik('抓取',target); print('预抓来源', '原 pos1' if fallback else '平移 pos1',np.round(hover,3),flush=True)
    save('reference.json',dict(info,hover=hover,fallback=fallback,ik_hover=qh,ik_grasp=qg,grasp_ok=qg is not None))
    check(qg is not None and hover[2]>target[2],'抓取无合规逆解或预抓高度异常'); route(cfg,pre,stamp,qh,qg,box,fk,opt.live,target,cycle)
if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument('--standby',action='store_true'); mode=p.add_mutually_exclusive_group()
    for key in ('--preview','--live'): mode.add_argument(key,action='store_true')
    p.add_argument('--resume-from',metavar='RUN'); p.add_argument('--return-observation',action='store_true'); p.add_argument('--cycle-once',action='store_true')
    p.add_argument('--speed',type=int,default=10,choices=[10]); p.add_argument('--delta-z-mm',type=float,default=DEFAULT_DELTA_Z_MM)
    for axis in 'xyz': p.add_argument('--d'+axis+'-mm',type=float,default=0.)
    opt=p.parse_args(); check(all(math.isfinite(n) for n in [opt.dx_mm,opt.dy_mm,opt.dz_mm]),'微调值无效'); a.front()
    check(130<=opt.delta_z_mm<=240 and 130<=opt.delta_z_mm+opt.dz_mm<=240,'Z 偏置超出合理区间')
    if opt.return_observation and not opt.resume_from: p.error('--return-observation 必须指定 --resume-from')
    with a.exclusive():
        run=dp.ROOT/'quick_runs'/dp.new_id(); run.mkdir(parents=True,exist_ok=False)
        print('本批目录',run,flush=True); log('start',options=vars(opt))
        try:
            if opt.cycle_once:
                from p1_from_view import ObservationCycle as Cycle
                with Cycle(opt,run,log,enter) as cycle: main(opt,cycle)
            else:
                if opt.standby: enter('终端就绪。回车只启动采图和路径预检，机械臂不会动。预抓会另行提示','START',lambda:None)
                main(opt)
        except (Exception,KeyboardInterrupt) as ex:
            log('abort',reason=repr(ex),cause=repr(ex.__cause__)); raise SystemExit(('已停止，请核对现场。' if opt.live else '预览停止，无运动或手部写入。')+str(ex))
