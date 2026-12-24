"""T005 现场离线回放。请单独用 Python -I -B 启动，不导入设备驱动或执行现场入口。"""
if __name__ == "__main__":
    from pathlib import Path
    import ast,os,sys,io,tempfile,hashlib,json,msvcrt,py_compile,math
    from types import SimpleNamespace as NS
    root=Path(__file__).resolve().parents[1];script=root/'run_rua_p1_p4.py';original=script.read_bytes()
    sha=lambda b:hashlib.sha256(b).hexdigest()
    assert script.resolve()==script and script.stat().st_nlink==1
    ref={"fk":[78.45667266845703,-337.415313720703,509.2537231445312,179.4127655029297,-1.39302396774292,-78.14076232910156]}
    data=original


    import unittest,time,logging,re,contextlib,struct
    import numpy as np,cv2
    from scipy.ndimage import binary_fill_holes,label
    from scipy.spatial.transform import Rotation
    from unittest.mock import patch
    def noaudit(event,args):
     if event.startswith(('socket.','ctypes.dlopen','os.add_dll_directory','subprocess.','os.system')):raise AssertionError(event)
    sys.addaudithook(noaudit)
    d=dict(__file__=str(script),__name__='offline_rua')
    exec(compile(data,str(script),'exec'),d);m=NS(**d)
    assert not set(sys.modules)&{'Robot','canfdHand','pyrealsense2','dump_pose'}
    with tempfile.TemporaryDirectory() as td:
     f=Path(td)/script.name;f.write_bytes(data);py_compile.compile(str(f),doraise=True)
    cfg=json.loads(m._pinned(m.RECIPE,'5d3829cbff71d9f9ee92243587344788da15171b29ec373b5c90b8cc7905d9f6'))
    braw=m._pinned(m.BASE/'robot_transfer_final.py','ecc034735f7033643a98da1c1d4f6b5dd3177888ba69329c3cbd277b9433ff53')
    def vector(x,n,label):
     assert len(x)==n and all(math.isfinite(i) for i in x);return list(x)
    bns={'math':math,'vector':vector,'Any':object}
    exec(compile(ast.Module(body=[f for f in ast.parse(braw).body if (isinstance(f,ast.FunctionDef) and f.name=='pose_matrix') or (isinstance(f,ast.Assign) and f.targets[0].id in ['ACTION_SEQUENCE','RECENTER'])],type_ignores=[]),'pinned_math','exec'),bns)
    b=NS(**bns);keys=b.ACTION_SEQUENCE
    path=root/'logs/rua_20261222_165438_529607'
    log=m._pinned(path/'run.log','cb4343c759d4613d311872fcb7dfd6397e04726f39ce20cb6a4b30c336c1c1d3').decode('utf-8')
    top=json.loads(re.search(r'p1 顶面 (\[.*?\])',log)[1]);taught=ref['fk']
    rt=b.pose_matrix(taught)[:3,:3]
    P=lambda p,c:(p,0,c,29,0)
    held=(P(245,0),P(219,247),P(165,243))
    empty=(P(248,0),P(253,0),P(252,0))
    def replay(phase='p1', lifted=held, on_target=False):
     calls=[];op=cfg['operation']
     sess=NS(b=b,cfg=cfg,check=lambda:None,frame_stamp=time.monotonic())
     qview={k:[1.]*6 for k in keys}
     sess.arm=NS(require_idle=lambda:dict(tcp=[1.]*6,joint=[1. if on_target else 0.]*6))
     sess.trace=NS(since=lambda t:[(t+1,lifted)],current=lambda:lifted)
     sess.vision=NS(dp=NS(delta=lambda a,b:max(abs(x-y) for x,y in zip(a,b))),close=lambda *a:True,DIR=path)
     def move(label,q):calls.append(('move',label));return dict(joint=q,tcp=[2.]*6)
     def fk(q):
      if q==op[keys[1]]['pos2']:return taught[:2]+[324.330078125]+taught[3:]
      if any(q==v.get(p)for v in op.values() for p in ('pos1','pos3')) or any(q==[op[k]['pos1'][0]+1]+op[k]['pos1'][1:] for k in (keys[0],keys[2])):return [5,6,600.,180.,0.,0.]
      return list(taught)
     def ik(g,r,**kw):
      calls.append(('ik',g));return list(r) if not kw.get('optional') else [r[0]+1]+r[1:]
     sess.move=move;sess.fk=fk;sess.ik=ik
     sess.vertical=lambda label,start,end:calls.append(('line',label,start,end))
     sess.placements={}
     sess._verify_endpoint=lambda p:None
     sess.placements["p2"]=m._TrayPlacement(m._Point(list(m.TRAY_PRE_Q),[0.]*6),
         m._Point(list(m.TRAY_POS2_Q),[0.]*6),m._Point(list(m.TRAY_LIFT_Q),[0.]*6))
     for k,idx,h in (('p3',5,35.),):
      q=cfg['operation'][keys[idx]]['pos2']
      lower=[50.,60.,410.,180.,0.,0.]
      high=lower.copy();high[2]+=h
      sess.placements[k]=m._Placement(m._Point(q,lower),m._Point([q[0]+1]+q[1:],high))
     sess.hand=NS(set_grip_hall_value=lambda t:calls.append(('set',t)) is None)
     sess.fingers=lambda *a:calls.append(a)
     return sess,calls,qview
    def sim_offset(task):
     return m.TOOL_GRIP_OFFSET_MM[task] or [6.,-4.,175.]
    def configured(opts):
     a=m._options(opts)
     if a.offsets['p2'] is None:a.offsets['p2']=tuple(sim_offset('p2'))
     return a
    def surface(s,task,obs):
     xyz=taught[:3]+rt@np.asarray(sim_offset(task))
     if task=='p3':xyz[2]+=324.330078125-taught[2]+m.P3_GRASP_RAISE_MM
     return xyz.tolist()
    class Sim(unittest.TestCase):
     def test_reference(self):
      offset=rt.T@(np.asarray(top)-taught[:3]);args=m._options(['--only','p1','--speed','15'])
      np.testing.assert_allclose(offset,args.offsets['p1'],atol=1e-10,rtol=0)
      q=m._grasp_goal(NS(b=b),'p1',taught,top,args)
      self.assertLess(math.dist(q,taught[:3]),.1)
      print('16:54 taught',taught[:3],'offset',offset.tolist(),'raw',q,'norm mm',math.dist(q,taught[:3]))
      dy=np.array([1.2,2.3,-3.4])
      q=m._grasp_goal(NS(b=b),'p1',taught,top+dy,args)
      np.testing.assert_allclose(np.subtract(q,taught[:3]),dy,atol=1e-10)
      for dv in ([121.,0,0],[0,0,31]):
       with self.assertRaises(RuntimeError):m._grasp_goal(NS(b=b),'p1',taught,np.add(top,dv),args)
     def test_recorded_depth(self):
      mask=cv2.imdecode(np.fromfile(path/'p1/mask.png',np.uint8),0)>0
      z=np.load(path/'p1/aligned_z16.npy',allow_pickle=False)
      k,scale,tcp=re.search(r'K=(\[.*?\])，深度比例=([0-9.eE+-]+)，拍摄 TCP=(\[.*?\])',log).groups()
      uv=json.loads(re.search(r'p1 9B 提示点 (\[.*?\])',log)[1])
      comp,pix=m._body_center(mask,uv);depth=m._pick_depth(z*float(scale),comp,pix)
      pc=np.linalg.solve(np.array(json.loads(k)),[*pix,1])*depth*1e3
      ext=np.array(cfg['camera_in_tool_m'],float);ext[:3,3]*=1e3
      surf=(b.pose_matrix(json.loads(tcp))@ext@np.append(pc,1))[:3]
      np.testing.assert_allclose(surf,top,atol=1e-7,rtol=0)
      print('replay',uv,pix,depth,surf.tolist())
     def test_default_speed_wire(self):
      from xmlrpc.client import dumps
      self.assertEqual(m.DEFAULT_SPEED,15.0)
      for args in ([],['--only','p3','--preview-only'],['--only','p4','--preview-only'],['--only','p3','--speed','15']):
       vel=m._options(args).speed
       self.assertEqual(vel,15.0)
       self.assertIn('<double>15.0</double>',dumps((vel,)))
      print('XML-RPC',dumps((15,)).split('<value>')[1].split('</value>')[0],'=>',dumps((vel,)).split('<value>')[1].split('</value>')[0])
     def test_cli(self):
      a=m._options(['--only','p1','--tool-offset','-14,-8,157'])
      self.assertEqual(a.offsets['p1'],(-14,-8,157));self.assertEqual(a.offsets['p4'],tuple(m.TOOL_GRIP_OFFSET_MM['p4']))
      a=m._options(['--offset-p3=-3,2,155','--offset-p4','1,0,160','--tray-hall','320','--p2-dxyz','-25,0,25'])
      self.assertEqual(a.offsets['p3'],(-3,2,155));self.assertEqual(a.offsets['p4'],(1,0,160));self.assertEqual(a.p2_dxyz,(-25,0,25))
      for n in (200,500):self.assertEqual(m._options(['--tray-hall',str(n)]).tray_hall,n)
      for opts in ('--preview-only','--only p2 --preview-only --pause-at-p2-grasp','--only p1 --pause-at-p2-grasp','--tray-hall 199','--tray-hall 501','--p2-dxyz 25.001,0,0','--p2-dxyz nan,0,0','--only p2 --dx 3','--tool-offset 0,0,160','--only p3 --offset-p1 0,0,1','--speed 16','--only p1 --tool-offset 1,2,3 --offset-p1 1,2,4'):
       with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):m._options(opts.split())
     def test_preview(self):
      for k in ('p1','p2','p3','p4'):
       for at in (False,True):
        s,c,v=replay(k,on_target=at)
        with patch.dict(d,{'_surface':surface}),self.assertLogs('rua',level='INFO') as logs:
         m._pair(s,k,v,m._options(['--only',k,'--preview-only']))
        moves=[e[1] for e in c if e[0]=='move']
        self.assertEqual(len(moves),0 if at else 1)
        if moves:self.assertTrue(moves[0].endswith('.observation'))
        self.assertEqual([e[0]for e in c if e[0]!='move'],['ik']*dict(p1=3,p2=4,p3=2,p4=3)[k])
        msg=' '.join(logs.output)
        self.assertIn('"%s": [%.3f, %.3f, %.3f],  # recommended_offset (mm)'%(k,*sim_offset(k)),msg)
        for part in ('goal [','(dX,dY,dZ)','GetInverseKinRef 通过','Z-goal[2]','review.png','高于目标=True'):self.assertIn(part,msg)
        self.assertEqual('pos3 GetInverseKinRef 通过' in msg,k=='p4')
     def test_failed_preview(self):
      for k in ('p3','p4'):
       for fail in ('goal','height','pos1')+ (('pos3',) if k=='p4' else ()):
        s,c,v=replay(k,on_target=True)
        fk=s.fk
        if fail=='height':s.fk=lambda q:taught
        else:
         count=iter(range(3));bad={'goal':0,'pos1':1,'pos3':2}[fail]
         s.ik=lambda g,r:None if next(count)==bad else list(r)
        with patch.dict(d,{'_surface':surface}),self.assertRaises(RuntimeError):
         m._pair(s,k,v,m._options(['--only',k,'--preview-only']))
        self.assertFalse([e for e in c if e[0]!='ik'])
     def test_p2(self):
      a=m._options('--only p2 --offset-p2 -13,4,155'.split())
      self.assertEqual(a.offsets['p2'],(-13,4,155))
      s,c,v=replay('p2')
      with patch.dict(d,{'_surface':surface,'_p2_pause':lambda *a:c.append(('pause',))}):
       m._pair(s,'p2',v,configured('--only p2 --tray-hall 320 --p2-dxyz -1,2,3 --pause-at-p2-grasp'.split()))
      np.testing.assert_allclose(np.subtract(c[1][1],taught),[-1,2,3,0,0,0],atol=1e-8)
      i=c.index(('pause',));self.assertEqual(c[i:i+4],[('pause',),('set',320),('grip',320),('set',250)])
      s,c,v=replay('p2')
      def abort(*a):raise KeyboardInterrupt
      s.fingers=abort
      with patch.dict(d,{'_surface':surface}),self.assertRaises(KeyboardInterrupt):
       m._pair(s,'p2',v,configured('--only p2 --tray-hall 320'.split()))
      self.assertEqual(c[-1],('set',250))
     def test_p2_dynamic(self):
      for delta in ([2.,-4.,3.],[-1.,2.,-2.]):
       s,c,v=replay('p2')
       with patch.dict(d,{'_surface':lambda *a:np.add(surface(*a),delta)}):
        m._pair(s,'p2',v,configured(['--only','p2']))
       targets=[e[1] for e in c if e[0]=='ik']
       self.assertEqual(len(targets),2)
       np.testing.assert_allclose(np.subtract(targets[0],taught),delta+[0.]*3,atol=1e-8)
       np.testing.assert_allclose(np.subtract(targets[1][:3],[5,6,600.]),delta,atol=1e-8)
       self.assertIn(('grip',250),c)
      for k in ('p1','p2','p3','p4'):
       s,c,v=replay(k)
       def no_surface(*a):raise RuntimeError('camera')
       with patch.dict(d,{'_surface':no_surface}),self.assertRaisesRegex(RuntimeError,'camera'):
        m._pair(s,k,v,configured(['--only',k]))
       self.assertTrue(all(e[0]=='move' and 'observation' in e[1] for e in c))
     def test_return_isolated(self):
      q0=cfg['operation'][keys[7]]['pos1']
      a=m._options(['--return-agv','--speed','15.0'])
      for opt in ('--only p2','--preview-only','--tool-offset 1,2,3','--pause-at-p2-grasp'):
       with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):m._options(['--return-agv']+opt.split())
      for state,labels in ((q0,['initial_pose','AGV.observation']),(cfg['initial_pose'],['AGV.observation']),(None,[])):
       s,c,v=replay()
       view=json.loads(m._pinned(m.AGV_VIEW,'f8a5513765d952b8165560fe6972213dfb5b578abe4f3cf41529eb64cea7a4b1'))['jt_cur_pos']
       v[keys[0]]=view
       s.arm.require_idle=lambda:dict(joint=state or view)
       s.connect=lambda stack,preview:c.append(('rxonly',preview))
       s.stop=lambda why:self.fail(why)
       with patch.dict(sys.modules,{'pyrealsense2':None,'rua_direct_006':None,'canfdHand':None}):
        m._execute(s,(),v,a)
       self.assertEqual(c,[('rxonly',True)]+[('move',label)for label in labels])
      s.arm.require_idle=lambda:dict(joint=[0.]*6)
      with self.assertRaises(RuntimeError):m._return_agv(s,v)
     def test_start_path(self):
      for delta in (44.99,45.,45.01,146.5):
       s,c,v=replay('p2')
       v[keys[2]]=[delta]+[0.]*5
       with patch.dict(d,{'_surface':surface}):
        m._pair(s,'p2',v,m._options(['--only','p2','--preview-only']))
       self.assertEqual([e[1]for e in c if e[0]=='move'],(['initial_pose']if delta>45 else [])+[keys[2]+'.observation'])
      s,c,v=replay('p2')
      v[keys[2]]=[63.]+[0.]*5
      with patch.dict(d,{'_surface':surface}):m._pair(s,'p2',v,configured([]))
      self.assertNotIn(('move','initial_pose'),c)
     def test_p2_fallback(self):
      s,c,v=replay('p2')
      s.ik=lambda g,r,**kw:None if kw.get('optional') else list(r)
      with patch.dict(d,{'_surface':surface}):m._pair(s,'p2',v,configured(['--only','p2']))
      self.assertNotIn(('move',keys[2]+'.pos1_shifted'),c)
      self.assertEqual(c.count(('move',keys[2]+'.pos1')),2)
      s,c,v=replay('p2')
      s.ik=lambda *a,**kw:None
      with patch.dict(d,{'_surface':surface}),self.assertRaises(RuntimeError):
       m._pair(s,'p2',v,configured(['--only','p2']))
      self.assertEqual(c,[('move',keys[2]+'.observation')])
     def test_p2_mask(self):
      a=np.zeros((480,640),bool);a[149:479,219:639]=True
      a[190:220,340:390]=False
      comp,pix=m._body_center(a,[412,312],'p2')
      self.assertFalse(comp[200,358])
      np.testing.assert_allclose(pix,[428.5,313.5],atol=.001)
      for k in ('p1','p3','p4'):
       with self.assertRaises(RuntimeError):m._body_center(a,[412,312],k)
      for msk in (np.roll(a,1,0),np.roll(a,1,1),np.roll(a,-149,0),np.roll(a,-219,1),np.ones_like(a),np.pad(np.ones((430,500),bool),((50,0),(140,0)))):
       with self.assertRaises(RuntimeError):m._body_center(msk,[340,310],'p2')
      with self.assertRaises(RuntimeError):m._body_center(a,[358,200],'p2')
     def test_tray_pipeline(self):
      s,c,v=replay('p2')
      rgb=np.zeros((480,640,3),np.uint8)
      z=np.full(rgb.shape[:2],.31);mask=np.zeros(z.shape,bool);mask[158:479,311:638]=True
      tcp=[12.,20.,530.,180.,0.,0.]; K=np.array([[600,0,320],[0,600,240],[0,0,1.]])
      def remote(event,req):
       c.append((event,req))
       if event=='find':
        self.assertEqual(req['messages'][-1]['content'][-1]['text'],m.TRAY_PROMPT)
        return [470,300]
       if event=='image':return {'image_id':hashlib.sha256(b'480x640:'+rgb.tobytes()).hexdigest()}
       self.assertEqual(req['points'],[[470,300]])
       return {'masks':[1]}
      s.vision=NS(close=lambda *a:True,request=lambda im:{'messages':[{'content':[{}]}]},grid=lambda x:x,parse=lambda x:x,
                  remote=remote,b64=lambda x:'',decode=lambda x:(b'',mask),write=lambda *a:None,review=lambda *a:c.append(('review',a[-1])))
      with patch.dict(d,{'_capture':lambda *a:(rgb,z,K,dict(tcp=tcp),time.monotonic())}):
       p=m._surface_once(s,'p2',dict(tcp=tcp))
      self.assertEqual([x[0]for x in c],['find','image','segment','review'])
      self.assertEqual(c[-1][1]['pixel'],[474,318])
      self.assertTrue(np.isfinite(p).all())
     def test_p2_depth(self):
      z=np.zeros((480,640));mask=np.zeros_like(z,bool);mask[140:390,290:590]=True
      y,x=np.ogrid[:480,:640];r2=(x-430)**2+(y-280)**2
      z[r2<=60**2]=.408;z[r2<40**2]=.440;z[r2>60**2]=.32
      z[r2<25**2]=.202;mask[r2<25**2]=False
      self.assertAlmostEqual(m._pick_depth(z,mask,(430,280),'p2'),.408)
      z[r2<=60**2]=0
      self.assertAlmostEqual(m._pick_depth(z,mask,(430,280),'p2'),.32)
      z[250:270,390]=np.linspace(.22,.44,20)
      self.assertAlmostEqual(m._pick_depth(z,mask,(430,280),'p2'),.32)
      z.fill(.451)
      with self.assertRaises(m._DepthUnavailable):m._pick_depth(z,mask,(430,280),'p2')
     def saved_frame(self,name,which):
      folder=root/'logs'/('rua_20261222_'+which)
      info=json.loads(m._pinned(root/'logs/top_filter_20261222_1943/offline_capture_replay.json','abcc5c5e74221e7d455c91d71331c09994eab8f35be2552819706eb03c0b2a3c'))['series'][name][which]
      seg=m._pinned(folder/'run.log', info['run']).decode('utf8').split('INFO 开始 '+name+' ')[1].split('INFO 开始 p')[0]
      image={k:m._pinned(folder/name/k,v) for k,v in info['hashes'].items()}
      K,scale,tcp=re.findall(r'K=(\[.*?\])，深度比例=([0-9.eE+-]+)，拍摄 TCP=(\[.*?\])',seg)[-1]
      K=np.array(json.loads(K));tcp=json.loads(tcp)
      z=np.load(io.BytesIO(image['aligned_z16.npy']),allow_pickle=False)*float(scale)
      mask=cv2.imdecode(np.frombuffer(image['mask.png'],np.uint8),0)>0
      uv=json.loads(re.search(r'9B 提示点 (\[.*?\])',seg)[1])
      ext=np.asarray(cfg['camera_in_tool_m'],float).copy();ext[:3,3]*=1000.
      cam=b.pose_matrix(tcp)@ext
      comp,pix=m._body_center(mask,uv,name)
      if name!='p2':comp,pix=m._top_center(z,comp,pix,K,cam)
      self.assertEqual(int(comp.sum()),info['n'])
      np.testing.assert_allclose(pix,info['pixel'],atol=.001)
      depth=m._pick_depth(z,comp,pix,name)
      xyz=(cam@np.r_[np.linalg.solve(K,[*pix,1.])*depth*1000,1.])[:3]
      np.testing.assert_allclose(xyz,info['top'],atol=1.e-6)
      pos=json.loads(re.search(r'示教位置 (\[.*?\])',seg)[1])
      ori=json.loads(re.search(r'GetInverseKinRef code=0，目标 (\[.*?\])',seg)[1])[3:]
      pose=pos+ori
      goal=m._grasp_goal(NS(b=b),name,pose,xyz,m._options([]))
      return xyz,pose,goal
     def test_p3_retraction(self):
      xyz,pose,goal=self.saved_frame('p3','193014_947990')
      np.testing.assert_allclose(np.subtract(goal,pose[:3]),[0,0,2.5],atol=1.e-6)
      args=m._options(['--only','p3'])
      self.assertEqual(args.offsets['p4'],(-34.617,5.038,152.539))
      self.assertEqual(args.place_offsets['p3'],(0.,5.45,2.5))
      s,_,_=replay()
      self.assertAlmostEqual(m._p3_height(s,pose,goal,s.placements['p3'],args),0.,places=6)
      for z in [-4.99,4.99,5.001,-5.001]:
       current=np.add(goal,[0.,0.,z])
       if abs(z)>5:
        with self.assertRaisesRegex(RuntimeError,'抓高残差'):m._p3_height(s,pose,current,s.placements['p3'],args)
       else:self.assertAlmostEqual(m._p3_height(s,pose,current,s.placements['p3'],args),z,places=6)
     def test_real_top_history(self):
      pts=[self.saved_frame('p3',q)[0] for q in ('174823_705507','191442_893367','193014_947990')]
      # 用机身光流估计实际位移，分开计算跨批真实移动和轮廓造成的差别。
      for i,j,dx in [(0,1,4.77),(1,2,.97),(0,2,5.82)]:
       self.assertLess(abs(pts[j][0]-pts[i][0]-dx),1.3)
      self.assertLess(abs(pts[2][0]-pts[1][0]),1.7)
      p=[self.saved_frame('p4',q)[0]for q in ('175147_411215','191442_893367')]
      np.testing.assert_allclose(p[1]-p[0],[-1.92049,5.14800,.27659],atol=.001)
      for k in ('p1','p2','p4'):
       for q in ('191442_893367','193014_947990'):self.saved_frame(k,q)
     def test_top_slope_and_fixture(self):
      size=(160,200);y,x=np.indices(size)
      K=np.array([[300.,0,99.5],[0,300.,79.5],[0,0,1.]])
      cam=b.pose_matrix([0,0,500,180,22,0])
      ray=-(cam[2,:3]@np.linalg.inv(K))
      scale=ray[0]*x+ray[1]*y+ray[2]
      shape=(y>=30)&(y<130)&(x>=35)&(x<165)
      combined=shape|((y>=60)&(y<95)&(x>=165)&(x<186))
      z=np.where(shape,.290,.321)/scale
      z[56:59,68:113]=0;z[67:69,55:66]=np.nan
      filtered,p=m._top_center(z,combined,(110.,80.),K,cam)
      self.assertFalse(np.any(filtered&~shape))
      self.assertFalse(filtered[57,70]);self.assertFalse(filtered[68,58])
      np.testing.assert_allclose(p,[99.5,79.5],atol=1.e-5)
      self.assertGreater(np.ptp(z[filtered]),.030)
     def test_top_minimum_and_edges(self):
      K=np.diag([600.,600.,1.]);cam=np.diag([-1.,1.,-1.,1.])
      mask=np.zeros((50,50),bool);mask[5:40,5:40]=True
      z=np.zeros_like(mask,dtype=float);z[12:22,11:21]=.3
      z[12,11]=.315;z[21,20]=.285;z[15,21]=.3151
      f,p=m._top_center(z,mask,(22.,22.),K,cam)
      self.assertEqual(f.sum(),100);self.assertFalse(f[15,21])
      np.testing.assert_allclose(p,[15.5,16.5])
      z[12,11]=np.nan
      with self.assertLogs('rua',level='WARNING')as record:raw,pt=m._top_center(z,mask,(22.,22.),K,cam)
      self.assertIs(raw,mask);self.assertEqual(pt,(22.,22.));self.assertIn('99 少于 100',record.output[0])
      z.fill(0.)
      with self.assertLogs('rua',level='WARNING'):raw,pt=m._top_center(z,mask,(22.,22.),K,cam)
      with self.assertRaises(m._DepthUnavailable):m._pick_depth(z,raw,pt,'p3')
     def test_place_both_directions_1mm(self):
      qroot=root/'logs/top_filter_20261222_1943'
      data=list(map(json.loads,m._pinned(qroot/'assembly_readonly.jsonl','e9854ca57ad8e1f9df48208b8e219cea3fd89a40c6366a217a265f5a9921a382').splitlines()))
      self.assertEqual(len(data),79)
      ref=cfg['operation'][keys[5]]['pos2']
      path={}
      for k,v in zip(data[1::2],data[2::2],strict=True):
       self.assertEqual((k['call'],v['call']),('GetInverseKinRef','GetForwardKin'))
       self.assertEqual(k['args'][2],ref)
       self.assertEqual((k['result'][0],v['result'][0]),(0,0))
       self.assertEqual(k['result'][1:],v['args'][0])
       self.assertLess(math.dist(k['args'][1],v['result'][1:]),.001)
       for j,origin,(lo,hi) in zip(v['args'][0],ref,cfg['limits']['joint_deg'],strict=True):
        self.assertTrue(lo<=j<=hi and abs(j-origin)<30)
       change=np.subtract(k['args'][1],data[0]['result'][1:])
       np.testing.assert_allclose(change[[0,1,3,4,5]],[0,5.45,0,0,0],atol=.00001)
       path[round(change[2]-2.5,5)]=v['args'][0]
      self.assertEqual(len(path),39)
      for indices in (range(35,-1,-1),range(36)):
       self.assertLess(np.abs(np.diff([path[i]for i in indices],axis=0)).max(),.73)
     def test_lift(self):
      for zz in (held,(P(234,0),P(235,20),P(245,0)),(P(250,-21),P(245,20),P(247,0))):
       s,c,v=replay(lifted=zz)
       with self.assertNoLogs('rua',level='WARNING'):m._check_lift(s)
      trace=m._pinned(root/'logs/rua_20261222_173219_987490/hand_trace.jsonl','b7b3ca4bd61ab1370b9b3a99abc88204cd61c8a2dd2b0df4af2f29bbdcd1382f')
      last=[r['hall_speed_current_temp_angle'] for r in map(json.loads,trace.splitlines()) if r['can_id']==641][-1]
      self.assertEqual([(e[0],e[2]) for e in last],[(243,0),(253,0),(249,0)])
      for zz in (empty,(P(235,20),P(235,-20),P(235,0)),last):
       for k in m.TASKS:
        s,c,v=replay(k,zz)
        with patch.dict(d,{'_surface':surface}),self.assertLogs('rua',level='WARNING') as logs:
         m._pair(s,k,v,configured(['--only',k]))
        self.assertEqual(sum('疑似空夹' in line for line in logs.output),1)
        self.assertIn(('grip',250),c);self.assertIn(('release',),c)
        self.assertTrue(any('PutDown' in str(x) for x in c))
        if zz is last and k=='p2':print('P2',logs.output, c)
     def test_lift_faults(self):
      s,c,v=replay(lifted=empty[:2])
      with self.assertRaisesRegex(RuntimeError,'缺提起后的三指反馈'):m._check_lift(s)
      with patch.object(m.time,'monotonic',side_effect=[0,2]),self.assertRaisesRegex(RuntimeError,'未收到提起后的新三指反馈'):m._check_lift(s)
      def fault():raise RuntimeError('ctrl fault')
      s.check=fault
      with self.assertRaisesRegex(RuntimeError,'ctrl fault'):m._check_lift(s)
     def test_sequences(self):
      a=configured([]);s,c,v=replay()
      checks=[]
      with patch.dict(d,{'_surface':surface,'_check_lift':lambda obj:checks.append(c[-1])}):
       for task in m.TASKS:m._pair(s,task,v,a)
      self.assertEqual(len(checks),4);self.assertEqual([e for e in c if e[0]=='grip'],[('grip',250)]*4)
      self.assertIn(('move','RECENTER.pos2'),c)
      self.assertIn(('move',keys[5]+'.pos3'),c);self.assertIn(('move',keys[6]+'.pos3'),c)
      self.assertEqual(c[-1],('move',keys[7]+'.pos1'))
      traykey=keys[3];j=c.index(('move',traykey+'.pos1'))
      self.assertEqual(c[j:j+6],[('move',traykey+'.pos1'),('move',traykey+'.q_pre'),
       ('move',traykey+'.pos2'),('release',),('move',traykey+'.q_lift'),('move',traykey+'.pos1')])
      for i,h,end in [(5,35.,'.pos3')]:
       label=keys[i];j=c.index(('move',label+'.pos1'))
       self.assertEqual([a[:2] for a in c[j:j+6]],[('move',label+'.pos1'),('move',label+'.pos2_above'),
        ('line',label+'.pos2_place'),('release',),('line',label+'.pos2_above'),('move',label+end)])
       self.assertAlmostEqual(c[j+2][2].tcp[2]-c[j+2][3].tcp[2],h)
       self.assertEqual(c[j+2][2:],c[j+4][2:][::-1])
       self.assertNotIn(('move',label+'.pos2'),c)
     def test_place_parameters(self):
      a=m._options(['--place-offset-p2','0,0,0','--place-offset-p3=0,-15,10'])
      self.assertEqual(a.place_offsets,{'p2':(0,0,0),'p3':(0,-15,10)})
      self.assertEqual(m._options([]).place_offsets,{'p2':(0.,0.,0.),'p3':(0.,5.45,2.5)})
      for opt in ['--place-offset-p2 0,0,1','--place-offset-p2 12,12,0','--place-offset-p3=0,0,-10.001','--place-offset-p3=0,nan,0',
                  '--only p2 --place-offset-p3=0,0,0','--return-agv --place-offset-p2 0,0,0',
                  '--place-offset-p3=1,2','--place-offset-p2=-inf,0,0']:
       with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):m._options(opt.split())
     def test_actual_p2_preview_1912(self):
      base=root/'logs/rua_20261222_191233_994206'
      raw=m._pinned(base/'run.log','73c927aad84f4b2b7a7f464a25254536cf0a6a792add62fbf30767444a6b725f').decode('utf8')
      self.assertFalse((base/'hand_trace.jsonl').exists())
      self.assertIn('p2 预览结束',raw)
      self.assertEqual(re.findall(r'GetInverseKinRef code=([0-9]+)',raw),['0']*4)
      folder=base/'p2'
      m._pinned(folder/'review.png','e646913246050d260be7b4512a2ea1d98458e1c322be3b87619efcab500cfc45')
      a=m._pinned(folder/'mask.png','54bd752c5ae6e7143a9de394182161d0b0ca0cf74a8b3329ff908abacc025d68')
      mask=cv2.imdecode(np.frombuffer(a,np.uint8),0)>0
      z=np.load(io.BytesIO(m._pinned(folder/'aligned_z16.npy','e5ee177966cf18ab626ce9fea756185c2704373f14d1d0bc8bd5304fba9d05df')),allow_pickle=False)
      uv=json.loads(re.search(r'p2 9B 提示点 (\[.*?\])',raw)[1])
      k,scale,tcp=re.search(r'K=(\[.*?\])，深度比例=([0-9.eE+-]+)，拍摄 TCP=(\[.*?\])',raw).groups()
      comp,pix=m._body_center(mask,uv,'p2')
      depth=m._pick_depth(z*float(scale),comp,pix,'p2')
      self.assertAlmostEqual(depth,.299,places=6)
      cam=np.linalg.solve(np.array(json.loads(k)),[*pix,1.])*depth*1e3
      ext=np.array(cfg['camera_in_tool_m']);ext[:3,3]*=1e3
      point=(b.pose_matrix(json.loads(tcp))@ext@np.append(cam,1.))[:3]
      ref=json.loads(re.search(r'GetInverseKinRef code=0，目标 (\[.*?\])',raw)[1])
      # 保留对归中前旧预览的复核，但该标定不再作为默认参数。
      args=m._options(['--speed','15.0','--offset-p2=6.371,-15.343,170.627'])
      self.assertEqual(args.offsets['p2'],(6.371,-15.343,170.627))
      np.testing.assert_allclose(b.pose_matrix(ref)[:3,:3].T@(point-ref[:3]),args.offsets['p2'],rtol=0,atol=.0005)
      goal=m._grasp_goal(NS(b=b),'p2',ref,point,args)
      self.assertLess(math.dist(goal,ref[:3]),.1)
      print('19:12 P2 same-frame error mm',math.dist(goal,ref[:3]))
      moved=m._grasp_goal(NS(b=b),'p2',ref,point+[1.,-2.,3.],args)
      np.testing.assert_allclose(np.subtract(moved,goal),[1.,-2.,3.],atol=1e-8)
     def test_current_after_recenter(self):
      base=root/'logs/rua_20261222_191442_893367'
      log=m._pinned(base/'run.log','10d7f8342468b957e51113608baceadbbf4fa4151a329260a814a3d933417b13').decode('utf8')
      self.assertLess(log.index('RECENTER.pos2 已停稳'),log.index('开始 p2 '))
      seg=log.split('开始 p2 ')[1].split('开始 p3 ')[0]
      folder=base/'p2'
      a=m._pinned(folder/'mask.png','af3ac59e0bdf54cb93df919906e044991471e63c6efc45273ffc8ab6b4398ce2')
      m._pinned(folder/'review.png','8c63dbdc43fbfd3febffda246602ab32667f6775eaab5a181e2f7521e9c95def')
      mask=cv2.imdecode(np.frombuffer(a,np.uint8),0)>0
      z=np.load(io.BytesIO(m._pinned(folder/'aligned_z16.npy','6ed94052c5090f9219511cce7cb723e6842d40b1de8f02e845fc93522886c5b5')),allow_pickle=False)
      uv=json.loads(re.search(r'p2 9B 提示点 (\[.*?\])',seg)[1])
      k,scale,tcp=re.search(r'K=(\[.*?\])，深度比例=([0-9.eE+-]+)，拍摄 TCP=(\[.*?\])',seg).groups()
      comp,pix=m._body_center(mask,uv,'p2')
      depth=m._pick_depth(z*float(scale),comp,pix,'p2')
      self.assertAlmostEqual(depth,.296,places=6)
      ext=np.array(cfg['camera_in_tool_m']);ext[:3,3]*=1e3
      pc=np.linalg.solve(np.array(json.loads(k)),[*pix,1.])*depth*1e3
      top=(b.pose_matrix(json.loads(tcp))@ext@np.append(pc,1.))[:3]
      np.testing.assert_allclose(top,json.loads(re.search(r'p2 顶面 (\[.*?\])',seg)[1]),rtol=0,atol=1e-7)
      new=m._pinned(root/'logs/registration_20261222_1914/revised_fk_ik_readonly.jsonl','4f9639ee681e43e4df3a33fa6effdacf95dd3966a750d5560130390a545c3af2')
      rec=json.loads(new.splitlines()[0]);self.assertEqual(rec['args'][0],cfg['operation'][keys[2]]['pos2'])
      self.assertEqual(rec['result'][0],0);ref=rec['result'][1:]
      arg=m._options(['--speed','15.0'])
      np.testing.assert_allclose(b.pose_matrix(ref)[:3,:3].T@(top-ref[:3]),arg.offsets['p2'],rtol=0,atol=5.e-7)
      g=m._grasp_goal(NS(b=b),'p2',ref,top,arg)
      self.assertLess(math.dist(g,ref[:3]),.1)
      print('P2 after RECENTER same-frame error mm',math.dist(g,ref[:3]))
      was=json.loads(re.search(r'p2 goal (\[.*?\])',seg)[1])
      np.testing.assert_allclose(np.subtract(g,was),[1.806,-7.925,.508],rtol=0,atol=.001)
      g2=m._grasp_goal(NS(b=b),'p2',ref,top+[1.,2.,-3.],arg)
      np.testing.assert_allclose(np.subtract(g2,g),[1.,2.,-3.],atol=1e-8)
     def test_p4_image_crosscheck(self):
      dots=[]
      for folder,loghash,imhash in [('175147_411215','0917ab08131ec63bed600adf85c390de424e9b6c811254be66627e7e0a9f3ecc','dbf7200f04374b49caac366ed04df72e9970786cce5375dbecefca5d9b0bc564'),
         ('191442_893367','10d7f8342468b957e51113608baceadbbf4fa4151a329260a814a3d933417b13','f918821154f00891ce082076cc89281626f1341c16cb3b815ea2882ee482ed86')]:
       p=root/'logs'/('rua_20261222_'+folder)
       m._pinned(p/'p4/review.png',imhash)
       log=m._pinned(p/'run.log',loghash).decode('utf8')
       dots.append(json.loads(re.search(r'p4 顶面 (\[.*?\])',log)[1]))
      np.testing.assert_allclose(np.round(np.subtract(dots[1],dots[0])[:2],2),[-1.87,5.45],atol=.00001)
      self.assertEqual(m.PLACE_OFFSET_MM['p3'][2],2.5)
      self.assertEqual(m.PLACE_OFFSET_MM['p3'],[0.,5.45,2.5])
      self.assertEqual(m.TOOL_GRIP_OFFSET_MM['p4'],[-34.617,5.038,152.539])
     def test_mask_1845_rejected(self):
      img=root/'logs/rua_20261222_184517_562026/p2'
      m._pinned(img/'review.png','3f8924fa0fd089e39d59e7917f43973e1e963fcf1d4526566b044b0bf1d4e2f5')
      mask=cv2.imdecode(np.frombuffer(m._pinned(img/'mask.png','9bcad6fb29cdb5bce0dd2e465cc2ea8c552ee879bee9bc1a4b32b0afe95d2303'),np.uint8),0)>0
      self.assertEqual((mask[:,-1].sum(),mask[-1,:].sum()),(194,66))
      with self.assertRaisesRegex(RuntimeError,'截断'):m._body_center(mask,[450,280],'p2')
     def test_plan_place_fallback(self):
      for refused,lift in [([],35.),([35.],30.),([35.,30.],25.),([35.,30.,25.],None)]:
       s,c,v=replay();ref=cfg['operation'][keys[5]]['pos2']
       s.fk=lambda q:[20.,30.,400.,180.,0.,0.]
       def mockik(p,r,optional=False):
        self.assertEqual(r,ref)
        self.assertEqual(p[:2],[19.,32.]);self.assertEqual(p[3:],[180.,0.,0.])
        c.append(p[2]-403.)
        return None if c[-1] in refused else list(r)
       s.ik=mockik
       if lift is None:
        with self.assertRaisesRegex(RuntimeError,'禁止斜撤'):m._place_plan(s,'p3',(-1.,2.,3.))
        self.assertEqual(c,[0.]+refused)
       else:
        plan=m._place_plan(s,'p3',(-1.,2.,3.))
        self.assertEqual(c[:2+len(refused)],[0.]+refused+[lift])
        self.assertEqual(plan.lower.tcp,[19.,32.,403.,180.,0.,0.])
        self.assertEqual(plan.above.tcp,[19.,32.,403.+lift,180.,0.,0.])
        self.assertLessEqual(max(np.diff(sorted(c[0:1]+c[1+len(refused):]))),10.0001)
     def test_intermediate_unreachable_and_transport(self):
      s,c,v=replay();s.fk=lambda q:[20.,30.,400.,180.,0.,0.]
      def solve(p,r,optional=False):
       c.append(p[2])
       return list(r) if p[2] in (400.,425.,430.,435.) else None
      s.ik=solve
      with self.assertRaisesRegex(RuntimeError,'禁止斜撤'):m._place_plan(s,'p3',(0.,0.,0.))
      def fault(p,r,optional=False):
       if optional:raise OSError('wire')
       return list(r)
      s.ik=fault
      with self.assertRaisesRegex(OSError,'wire'):m._place_plan(s,'p3',(0.,0.,0.))
     def test_real_place_replay(self):
      folder=root/'logs/place_revision_20261222_1902'
      raw=m._pinned(folder/'fk_ik_readonly.jsonl','57cd1747ff658b275c059b99bdafff54a7a49a415c9bf82a2c8c7838b9713fb6')
      lines=m._pinned(folder/'p3_line_readonly.jsonl','9e56e6ea6f7f1fa678e9f2f54f576e91ada373cccd41759367892549ca9600c9')
      joint=m._pinned(folder/'p2_joint_line_readonly.jsonl','d30b00cd4fc718ff1ff50e593e00ca8ea1e4a3be8cb790602f034e4adf37d66a')
      changed=m._pinned(root/'logs/top_filter_20261222_1943/assembly_readonly.jsonl','e9854ca57ad8e1f9df48208b8e219cea3fd89a40c6366a217a265f5a9921a382')
      rows=list(map(json.loads,(raw+lines+joint+changed).splitlines()))
      def query(name,*args):
       for rec in rows:
        if rec['call']==name and rec['args']==list(args):
         calls.append(rec['label']);return rec['result']
       self.fail(str((name,args)))
      calls=[];s,c,v=replay()
      def limits(q,lim):
       self.assertTrue(all(lo<=x<=hi for x,(lo,hi) in zip(q,lim['joint_deg'],strict=True)))
      s.b=NS(**vars(b),check_joints=limits)
      s.arm.call=query
      s.arm.rpc=NS(GetInverseKinRef=lambda *a:query('GetInverseKinRef',*a))
      s.ik=m._Station.ik.__get__(s);s.fk=m._Station.fk.__get__(s)
      start=json.loads(m.AGV_VIEW.read_bytes())['jt_cur_pos']
      v[keys[2]]=m._p2_view(start)
      self.assertLessEqual(max(abs(x-y)for x,y in zip(start,v[keys[2]])),4.)
      self.assertGreater(s.fk(v[keys[2]])[2],600.)
      a=configured([])
      self.assertEqual(m._preflight(s,('p2',),v,m._options(['--only','p2','--preview-only'])),{})
      s.stop=lambda why:c.append(('abort',why))
      s.connect=lambda *a,**kw:self.fail('connected before preflight')
      self.assertEqual([r['result'][0] for r in rows if r['label'] in ('p2_50.0','p2_45.0','p2_40.0')],[112]*3)
      plans=m._preflight(s,tuple(m.TASKS),v,a)
      place=plans['p3'];tp=plans['p2']
      self.assertEqual(tp.pre.q,list(m.TRAY_PRE_Q))
      self.assertEqual(tp.lift.q,list(m.TRAY_LIFT_Q))
      self.assertEqual(tp.lower.q,cfg['operation'][keys[3]]['pos2'])
      self.assertEqual([x for x in calls if x in ('p2_view','p2_pos2','q_pre','q_lift')][-4:],['p2_view','p2_pos2','q_pre','q_lift'])
      self.assertEqual(c,[])
      self.assertAlmostEqual(place.lower.tcp[2],408.670928955078,places=6)
      self.assertAlmostEqual(place.above.tcp[2],443.670928955078,places=6)
      ref3=s.fk(cfg['operation'][keys[5]]['pos2'])
      np.testing.assert_allclose(np.subtract(place.lower.tcp,ref3),[0.,5.45,2.5,0,0,0],atol=1e-7)
      np.testing.assert_allclose(np.subtract(place.above.tcp,place.lower.tcp),[0,0,35.,0,0,0],atol=1e-7)
      self.assertLess(math.hypot(*a.place_offsets['p3'][:2]),15.)
      self.assertEqual([x for x in calls if x.startswith('assembly_')],['assembly_0','assembly_4','assembly_1','assembly_2','assembly_3'])
      self.assertEqual([x for x in calls if x.startswith('fk_checked_')],['fk_checked_0','fk_checked_4','fk_checked_1','fk_checked_2','fk_checked_3'])
      print('Recorded controller FK/IK replay',calls)
     def test_no_release_on_failed_descent(self):
      s,c,v=replay()
      def fail(*a):raise RuntimeError('descent')
      s.vertical=fail
      for k,i in (('p2',3),('p3',5)):
       s._verify_endpoint=fail
       with self.assertRaisesRegex(RuntimeError,'descent'):m._place(s,k,keys[i],cfg['operation'][keys[i]],s.placements[k])
       self.assertNotIn(('release',),c)
     def test_preflight_before_connect(self):
      s,c,v=replay()
      s.stop=lambda why:c.append(('abort',why))
      s.connect=lambda *a,**kw:self.fail('设备连接过早')
      s.fk=lambda q:[0.,0.,600.,180.,0.,0.]
      s.b=NS(**vars(b),check_joints=lambda *a:None)
      with self.assertRaisesRegex(RuntimeError,'高度顺序异常'):m._execute(s,tuple(m.TASKS),v,configured([]))
      self.assertEqual([e[0] for e in c],['abort'])
      with self.assertRaisesRegex(RuntimeError,'不匹配'):m._tray_plan(s,(0.,1.,0.))
     def test_p2_interpolation(self):
      # 离线读几何常量。各段 1001 个采样，220 mm 和 Y±25 是参考模型，不代表实际 CAN 开度。
      links=next(ast.literal_eval(f.value) for f in ast.parse((root/'pi05_live/pi05_p1_bridge.py').read_bytes()).body
       if isinstance(f,ast.Assign) and isinstance(f.targets[0],ast.Name) and f.targets[0].id=='LINKS')
      def transforms(qs):
       t=np.tile(np.eye(4),(len(qs),1,1))
       for j,(dx,dy,dz,rx) in enumerate(links):
        a=np.tile(np.eye(4),(len(qs),1,1))
        a[:,:3,3]=(dx,dy,dz)
        a[:,:3,:3]=Rotation.from_euler('XZ',np.column_stack([np.full(len(qs),rx),np.deg2rad(qs[:,j])])).as_matrix()
        t=t@a
       return t
      op=cfg['operation'][keys[3]];q1,q2=op['pos1'],op['pos2']
      pre,lift=m.TRAY_PRE_Q,m.TRAY_LIFT_Q
      np.testing.assert_allclose(np.subtract(pre,q2),[0,7,-1.5,3.5,0,0],atol=1e-8)
      np.testing.assert_allclose(np.subtract(lift,q2),[0,14,-3,7,0,0],atol=1e-8)
      tf0=transforms(np.array([q2]))[0]
      refs=root/'logs/place_revision_20261222_1902/p2_joint_line_readonly.jsonl'
      for rec in map(json.loads,refs.read_bytes().splitlines()):
       matrix=transforms(np.array(rec['args']))[0]
       self.assertEqual(rec['result'][0],0)
       expected=b.pose_matrix(rec['result'][1:])
       self.assertLess(np.linalg.norm(matrix[:3,3]-expected[:3,3]),.1)
       self.assertLess(np.rad2deg(Rotation.from_matrix(matrix[:3,:3].T@expected[:3,:3]).magnitude()),.001)
      lo,hi=np.asarray(cfg['limits']['joint_deg']).T
      for name,qa,qb in [('enter',q1,pre),('lower',pre,q2),('clear',q2,lift),('out',lift,q1)]:
       q=np.linspace(qa,qb,1001)
       self.assertTrue(np.all((q>=lo)&(q<=hi)))
       mat=transforms(q)
       direction=-1 if name in ('enter','lower') else 1
       self.assertTrue(np.all(direction*np.diff(mat[:,2,3])>0))
       for y in (-25.,0.,25.):
        tip=np.array([0,y,220.,1.]);xyz=(mat@tip-tf0@tip)[:,:3]
        z=xyz[:,2]
        self.assertTrue(np.all(direction*np.diff(z)>0))
        if name in ('clear','lower'):
         self.assertLess(np.max(np.linalg.norm(xyz[z<=38.,:2],axis=1)),.8)
        if name=='enter':self.assertGreater(z.min(),40.8)
        if name=='out':self.assertGreater(z.min(),83.4)
     def test_tray_release_and_retreat(self):
      s,c,v=replay()
      s.move=lambda label,q:c.append((label,q))
      s._verify_endpoint=lambda p:c.append(('verify',p.q))
      step=keys[3];dest=cfg['operation'][step]
      m._place(s,'p2',step,dest,s.placements['p2'])
      expected=[(step+'.pos1',dest['pos1']),(step+'.q_pre',list(m.TRAY_PRE_Q)),('verify',list(m.TRAY_PRE_Q)),
        (step+'.pos2',dest['pos2']),('verify',dest['pos2']),('release',),(step+'.q_lift',list(m.TRAY_LIFT_Q)),
        ('verify',list(m.TRAY_LIFT_Q)),(step+'.pos1',dest['pos1'])]
      self.assertEqual(c,expected)
      c.clear()
      def fail_at_pos2(p):
       if p.q==dest['pos2']:raise RuntimeError("pos2")
      s._verify_endpoint=fail_at_pos2
      with self.assertRaisesRegex(RuntimeError,"pos2"):m._place(s,'p2',step,dest,s.placements['p2'])
      self.assertNotIn(('release',),c)
     def test_vertical_wire_and_settle(self):
      import copy
      s,c,v=replay()
      s.cfg=copy.deepcopy(cfg)
      s.cfg['motion'].update(linear_speed_percent=15.,settle_s=.5)
      s.b=NS(**vars(b),check_joints=lambda *a:None)
      plan=s.placements['p3']
      def at(point):return dict(joint=point.q,tcp=point.tcp)
      states=iter([at(plan.above),at(plan.lower)])
      s.arm=NS(require_idle=lambda:next(states),call=lambda *a:c.append(a),
               wait_target=lambda tcp,joint:c.append(('wait',tcp,joint)))
      s._verify_endpoint=m._Station._verify_endpoint.__get__(s)
      with patch.object(m.time,'sleep',lambda sec:c.append(('sleep',sec))):
       m._Station.vertical(s,'down',plan.above,plan.lower)
      self.assertEqual(c,[('MoveL',plan.lower.q,plan.lower.tcp,0,0,15.,0.,100.,-1.,0,[0.]*4,0,0,[0.]*6),
                         ('wait',plan.lower.tcp,False),('sleep',.5)])
      self.assertIs(type(c[0][5]),float)
      c.clear()
      with self.assertRaisesRegex(RuntimeError,'非竖直'):
       m._Station.vertical(s,'invalid',plan.above,m._Point(plan.lower.q,[999.]+plan.lower.tcp[1:]))
      states=iter([at(plan.lower)])
      with self.assertRaisesRegex(RuntimeError,'构型'):m._Station.vertical(s,'down',plan.above,plan.lower)
      self.assertEqual(c,[])
     def test_alarms(self):
      for code in (1,2,4,8,16,9,10,12,24):
       tr=m._HandTrace();tr.feed(0x601,bytes((238,4,0,0,code,0)),1)
       self.assertEqual(bool(tr.fault),code!=8)
      tr=m._HandTrace();tr.feed(0x601,b'\xee\x04\x00\x00\x08\x00',1,1);self.assertTrue(tr.fault)
      for f in (root/'logs').glob('rua_20261222_162*/run.log'):
       alarm=bytes.fromhex(next(t for t in f.read_text('utf8').splitlines()if '0x601' in t).split('hex=')[1].split()[0])
       self.assertEqual(m._hand_diagnosis(alarm),('block','M3=0x08(MOT_BLOCK)'))
     def test_warn(self):
      sess=NS(arm=NS(require_idle=lambda:None),check=lambda:None,hand=NS(grip=lambda:True,get_grip_hall_value=lambda:250),b=NS(wait_hand_ready=lambda dev:True),trace=NS(current=lambda:held,settled=lambda *a:held,since=lambda t:[]))
      with self.assertLogs('rua',level='WARNING') as captured:m._Station.fingers(sess,'grip',250)
      self.assertIn('F1 电流为 0',captured.output[0])
     def test_pause_confirm_cancel(self):
      s,c,v=replay('p2')
      s.arm.require_idle=lambda:dict(joint=[1.]*6)
      s.trace.current=lambda:(P(-2,0),P(-3,0),P(-3,0))
      for key in ('x','\r'):
       with patch.object(msvcrt,'kbhit',side_effect=[False,True]),patch.object(msvcrt,'getwch',return_value=key):
        if key=='x':
         with self.assertRaises(RuntimeError):m._p2_pause(s,[1.]*6)
        else:m._p2_pause(s,[1.]*6)
      with patch.object(msvcrt,'kbhit',side_effect=[False,True]),patch.object(msvcrt,'getwch',return_value='\r'):
       with self.assertRaises(RuntimeError):m._p2_pause(s,[2.]*6)
     def test_no_hand_preview(self):
      import types,contextlib
      events=[]
      fake=types.ModuleType("dump_pose");fake.__file__=str(root/'dump_pose.py')
      fake.receiver=lambda:NS(start=lambda:events.append('start'),close=lambda:events.append('close'))
      st=NS(check=lambda:None,_receive=lambda:events.append('monitor'),done=m.threading.Event(),
            arm=NS(require_idle=lambda:events.append('idle')))
      with patch.dict(sys.modules,{'dump_pose':fake,'canfdHand':None}),contextlib.ExitStack() as stack:
       m._Station.connect(st,stack,preview=True)
      self.assertTrue(st.done.is_set());self.assertEqual(sorted(events),['close','idle','monitor','start'])
     def test_real_q_targets(self):
      s,c,v=replay();moves=[]
      s.move=lambda name,q:moves.append((name,q)) or dict(tcp=[2.]*6,joint=q)
      with patch.dict(d,{'_surface':surface}):
       m._pair(s,'p1',v,m._options(['--only','p1']))
      self.assertEqual(moves[-2:],[('RECENTER.pos1',cfg['operation'][b.RECENTER]['pos1']),('RECENTER.pos2',cfg['operation'][b.RECENTER]['pos2'])])
      moves.clear()
      with patch.dict(d,{'_surface':surface}):m._pair(s,'p2',v,configured(['--only','p2']))
      self.assertEqual(moves[0][0],keys[2]+'.observation')
      self.assertEqual(moves[2][0],keys[2]+'.ik_grasp')
      self.assertEqual(moves[3][0],keys[2]+'.pos1_shifted')
      self.assertEqual(moves[4][0],keys[2]+'.pos1')
      self.assertEqual(moves[5][0],keys[3]+'.pos1')
    res=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Sim))
    assert res.wasSuccessful()
