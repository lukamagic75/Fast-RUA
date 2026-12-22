from pathlib import Path
import base64,ast,io,sys,os,math,hashlib,json,tempfile,py_compile,types,unittest
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_fill_holes,label
w=Path(__file__).resolve().parents[1]
review_src=(w/'review_p2.py').read_bytes()
def deny(e,a):
 if e in ('socket.__new__','socket.connect','socket.bind','socket.sendto','os.startfile','os.system','ctypes.dlopen','subprocess.Popen','os.add_dll_directory'):raise RuntimeError(e)
 if e=='open' and isinstance(a[0],(str,bytes)) and any(k in str(a[0]).lower() for k in ('holdout','webmodbus','field_capture','canfdhand')):raise RuntimeError('no hardware code or archives')
sys.addaudithook(deny)
sys.path.insert(0,str(w))
import run_rua_p1_p4 as m
assert not set(sys.modules)&{'Robot','pyrealsense2','dump_pose','canfdHand'}
x=types.ModuleType('review_p2');x.__file__=str(w/'review_p2.py')
exec(compile(review_src,x.__file__,'exec'),x.__dict__)
assert x.hashed((w/'run_rua_p1_p4.py').read_bytes())==x.SCRIPT_SHA
assert x.hashed((w/'lib/recipe.json').read_bytes())==x.RECIPE_SHA
recipe=(w/'lib/recipe.json').read_bytes()
cfg=json.loads(recipe)
class Check(unittest.TestCase):
 def setUp(self):
  t=tempfile.TemporaryDirectory()
  self.addCleanup(t.cleanup)
  root=self.root=Path(t.name).resolve()
  (root/'lib').mkdir()
  (root/'lib'/'recipe.json').write_bytes(recipe)
  run=self.run=root/'logs'/'rua_20990101_100000_000000'
  folder=self.folder=run/'p2'
  folder.mkdir(parents=True)
  a=np.zeros((480,640),np.uint8)
  a[140:341,220:421]=255
  ok,png=cv2.imencode('.png',a)
  (folder/'mask.png').write_bytes(png.tobytes())
  fake=np.zeros((480,1280,3),np.uint8)
  fake[:,640:,0]=a
  (folder/'review.png').write_bytes(cv2.imencode('.png',fake)[1].tobytes())
  (folder/'image.json').write_text(json.dumps(dict(image_id=x.hashed(b"480x640:"+fake[:,:640,::-1].tobytes()))))
  (folder/'segment.json').write_text(json.dumps(dict(masks=[dict(png_b64=base64.b64encode(png.tobytes()).decode())])))
  np.save(folder/'aligned_z16.npy',np.full((480,640),300,np.uint16),allow_pickle=False)
  k=[[600.,0.,320.],[0.,600.,240.],[0.,0.,1.]]
  tcp=[21.,44.,650.,179.,2.,-78.]
  R=x.pose(tcp)[:3,:3]
  ext=np.array(cfg['camera_in_tool_m'],float);ext[:3,3]*=1000
  top=(x.pose(tcp)@ext@np.array([0.,0.,300.,1.]))[:3]
  o=[-12.2,3.4,162.125]
  taught=list((top-R@o).tolist())+tcp[3:]
  ref=cfg['operation']['HMIRobotCatchTrayFromAGV']['pos2']
  self.log='P2_VIEW 关节 [1,2,3,4,5,6]，FK [21,44,650,179,2,-78]\\n本次 p2，关节速度 15.0\n观察预览\n相机 K='+str(k)+'，深度比例=0.001，拍摄 TCP='+str(tcp)+'\n'
  self.log+='p2 9B 提示点 [310, 221]\nGetInverseKinRef code=0，目标 '+str(taught)+'，参考关节 '+str(ref)+'\n'
  self.log+='p2 Tray.pos2 GetInverseKinRef 通过\n"p2": '+str(o)+',  # recommended_offset (mm)\n'
  self.log+='p2 顶面 '+str(top.tolist())+'\np2 抓取 GetInverseKinRef 通过\np2 pos1_shifted GetInverseKinRef 通过\n高于目标=True\n'
  self.log+='p2 预览结束，保留观察位，不下探、不操作手。叠图 '+str(folder/'review.png')+'\n所选程序段全部结束\n'
  (run/'run.log').write_bytes(self.log.encode('utf8'))
 def test_capture(self):
  p,d=x.evaluate(self.root,m)
  self.assertLess(d['same_frame_error_mm'],1e-6)
  self.assertEqual(d['offset_p2'],[-12.2,3.4,162.125])
  vals=m._options(['--speed','15.0','--offset-p2=-12.200,3.400,162.125'])
  self.assertEqual(list(vals.offsets['p2']),d['offset_p2'])
  self.assertFalse(p.exists())
 def test_old_view_rejected(self):
  (self.run/'run.log').write_bytes(self.log.replace('P2_VIEW','AGV_VIEW').encode('utf-8'))
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_single_pane_rejected(self):
  (self.folder/'review.png').write_bytes((self.folder/'mask.png').read_bytes())
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_foreign_image_rejected(self):
  (self.folder/'image.json').write_text(json.dumps(dict(image_id="0"*64)))
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_swapped_mask_rejected(self):
  (self.folder/'segment.json').write_text(json.dumps(dict(masks=[dict(png_b64='AAAA')])))
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_no_stale(self):
  (self.root/'logs'/'rua_20990101_110000_000000').mkdir()
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_changed_offset(self):
  (self.run/'run.log').write_bytes(self.log.replace('162.125','163.125').encode('utf8'))
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_changed_depth(self):
  np.save(self.folder/'aligned_z16.npy',np.full((480,640),350,np.uint16),allow_pickle=False)
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_bad_ik(self):
  (self.run/'run.log').write_bytes(self.log.replace('高于目标=True','高于目标=False').encode('utf8'))
  self.assertRaises(ValueError,x.evaluate,self.root,m)
 def test_real_hand_disallowed(self):
  (self.run/'hand_trace.jsonl').touch()
  self.assertRaises(ValueError,x.evaluate,self.root,m)
suite=unittest.defaultTestLoader.loadTestsFromTestCase(Check)
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
