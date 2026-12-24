"""Validate raw input hashes and original vision receipts, reading only whitelisted paths."""
from __future__ import annotations
import json, hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
import numpy as np
import cv2

INDEX='1a56f6042ed246c13a476fb6f8fa06f5904a423ff65e2db4d06d118e03b542de'
HISTORIC='902eeed149258e37d134032653cfad87719ce860b52b1dcdca495ff5ca75de90'
NOTES={'18_G':'点击位于画面底边夹具，机身未完整入镜','18_J':'点击落在旋翼格栅，非中央实面',
       '18_L':'画面中未见无人机','19_M':'点击位于可见机身中段，待人工复核',
       '19_Q':'点击落在右下方夹具','19_Q2':'点击落在右下方夹具','19_R':'旋翼格栅区域，机身被截断'}

@dataclass(frozen=True)
class Frame:
    """Represent one optical frame without controller or robot state."""
    tag:str
    rgb:Path
    mask:np.ndarray
    z:np.ndarray
    k:np.ndarray
    point:dict[str,Any]
    review:str

def digest(path:Path)->str:
    """Return SHA256 of a named ordinary file."""
    if not path.is_file() or path.is_symlink():
        raise ValueError('ordinary input file required')
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _frame(tag:str,rgb:Path,path:Path,z:np.ndarray,k:list[list[float]],pt:dict[str,Any])->Frame:
    assert digest(path)==pt['mask_sha256'] and pt['status']=='mask_returned'
    mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)>0
    assert z.shape==mask.shape==(480,640) and mask.sum()==pt['area_px']
    assert not pt['forwarded'] and pt['prompt']['points']==[pt['uv']]
    return Frame(tag,rgb,mask,z,np.asarray(k),pt,NOTES.get(tag,'历史同帧人工提示参照命中，未核三维真值'))

def frames(root:Path,old:Path)->Iterator[Frame]:
    """Yield seven independent replays and three immutable historic snapshots."""
    if not __debug__:
        raise RuntimeError('assertions required')
    pred=root/'pred'
    assert digest(pred/"lock.json")=="d60e1f85e4ed3e036405bffc578ccc8d7ba42160d238019dfd63d706a1335679"
    assert digest(root/'input/index.json')==INDEX
    lock=json.loads((pred/'lock.json').read_bytes())
    assert json.loads((pred/'pre.json').read_bytes())['index']==INDEX
    for row in json.loads((root/'input/index.json').read_bytes()):
        tag=row['tag']
        assert tag in NOTES
        d=root/'input'/tag
        p=pred/tag
        receipt=json.loads((p/'receipt.json').read_bytes())
        assert digest(p/'receipt.json')==lock[tag+'/receipt.json']
        assert digest(d/'rgb.png')==receipt['rgb']==row['rgb']
        assert digest(d/'depth.npy')==receipt['depth']==row['depth']
        result,=(p/'harness').glob('*/result.json')
        assert digest(result)==receipt['result']==lock[str(result.relative_to(pred))]
        assert not receipt['motion_authorized'] and not receipt['release'] and not receipt['refused']
        assert receipt['point']==json.loads(result.read_bytes(),parse_constant=lambda _:None)['verdict']['observation']
        yield _frame(tag,d/'rgb.png',p/'mask.png',np.load(d/'depth.npy',allow_pickle=False),row['K'],receipt['point'])
    p=old/'B-03-V2'
    assert digest(p/'prediction_lock.json')==HISTORIC
    lock=json.loads((p/'prediction_lock.json').read_bytes())
    assert digest(p/'predictions.json')==lock['predictions.json']
    assert digest(p/'before.sha256')=='7b427476ce5a317de4cfeae393642034ef12ed377b8871a2505a4f95333cac07'
    assert digest(old/'live/session.json') in (p/'before.sha256').read_text()
    cam=json.loads((old/'live/session.json').read_bytes())
    for i,r in enumerate(json.loads((p/'predictions.json').read_bytes())):
        tag=r['frame']
        assert tag==f'frame_{i:02d}' and i<3
        d=old/'live'/tag
        assert digest(d/'rgb.png')==r['rgb_sha256']
        assert digest(d/'aligned_z16.npy')==r['aligned_sha256']
        z=np.load(d/'aligned_z16.npy',allow_pickle=False).astype('f')*cam['depth_scale_m']
        yield _frame(tag,d/'rgb.png',p/'prediction'/tag/'mask.png',z,cam['color']['K'],r['obs'])
