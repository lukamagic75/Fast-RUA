"""离线回算本机最近一次 P2 空托盘预览。不得启动 RUA 或设备。"""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
SCRIPT_SHA="9394b38ef2d460066a3ceb8ee9191311655af636d9f31a759f61fd5ee3553f94"
RECIPE_SHA="5d3829cbff71d9f9ee92243587344788da15171b29ec373b5c90b8cc7905d9f6"

def need(yes, why):
    if not yes:
        raise ValueError(why)

def hashed(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    need(path.resolve()==path and path.is_file() and path.stat().st_nlink==1
         and path.stat().st_size<16*1024*1024,"文件异常 "+path.name)
    return path.read_bytes()

def pose(tcp):
    q=np.asarray(tcp,float)
    need(q.shape==(6,) and np.isfinite(q).all(),"位姿格式异常")
    a=np.eye(4)
    a[:3,:3]=Rotation.from_euler("xyz",q[3:],degrees=True).as_matrix()
    a[:3,3]=q[:3]
    return a

def evaluate(root,runner):
    logs=root/"logs"
    runs=sorted(p for p in logs.glob("rua_*") if p.is_dir())
    need(bool(runs),"缺少预览批次")
    run=runs[-1]
    logdata=read(run/"run.log")
    log=logdata.decode("utf-8")
    marks=("本次 p2，关节速度","观察预览","p2 Tray.pos2 GetInverseKinRef 通过",
           "p2 抓取 GetInverseKinRef 通过","高于目标=True","p2 预览结束","所选程序段全部结束")
    need("P2_VIEW 关节 " in log, "预览不是 P2 新观察位，需重新校准")
    need(all(k in log for k in marks) and re.search(r"p2 pos1(?:_shifted)? GetInverseKinRef 通过",log)
         and not (run/"hand_trace.jsonl").exists() and " ERROR " not in log,
         "最新批次必须是成功的 P2 单段预览，含参考点、抓取和预抓逆解")
    path=Path(log.split("不操作手。叠图 ")[-1].splitlines()[0])
    need(path.name=="review.png" and path.parent in (run/"p2", run/"p2/retry_1"),"批次或叠图路径异常")
    review=read(path)
    maskdata=read(path.parent/"mask.png")
    zdata=read(path.parent/"aligned_z16.npy")
    recipe=read(root/"lib/recipe.json")
    need(hashed(recipe)==RECIPE_SHA,"配方变更，旧预览失效")
    cfg=json.loads(recipe)
    mask=cv2.imdecode(np.frombuffer(maskdata,np.uint8),0)>0
    overlay=cv2.imdecode(np.frombuffer(review,np.uint8),1)
    z=np.load(io.BytesIO(zdata), allow_pickle=False)
    need(z.shape==mask.shape==(480,640) and z.dtype==np.uint16 and
         overlay is not None and overlay.shape==(480,1280,3),"预览图尺寸或深度错误")
    # 006 写出左原图、右叠图。用左图的 RGB 原始字节复核本批 SAM3 的图像身份。
    rgb_key=hashed(b"480x640:"+overlay[:,:640,::-1].tobytes())
    image=read(path.parent/"image.json")
    segment=read(path.parent/"segment.json")
    need(json.loads(image)["image_id"]==rgb_key,"左原图与 SAM3 输入不符")
    candidates=json.loads(segment)["masks"]
    need(any(base64.b64decode(item["png_b64"],validate=True)==maskdata for item in candidates),
         "掩码与本帧所有分割候选均不符")
    k,scale,tcp=re.findall(r"相机 K=(\[.*?\])，深度比例=([0-9.eE+-]+)，拍摄 TCP=(\[.*?\])",log)[-1]
    K=np.asarray(json.loads(k),float)
    uv=json.loads(re.findall(r"p2 9B 提示点 (\[.*?\])",log)[-1])
    component,pix=runner._body_center(mask,uv,"p2")
    depth=runner._pick_depth(z*float(scale),component,pix,"p2")
    pc=np.linalg.solve(K,[*pix,1.])*depth*1000.
    camera=np.array(cfg["camera_in_tool_m"],float)
    camera[:3,3]*=1000.
    top=(pose(json.loads(tcp))@camera@np.append(pc,1.))[:3]
    logged=json.loads(re.findall(r"p2 顶面 (\[.*?\])",log)[-1])
    need(math.dist(top,logged)<1e-5,"深度、中心或手眼回算不一致")
    txt,ref=re.findall(r"GetInverseKinRef code=0，目标 (\[.*?\])，参考关节 (\[.*?\])",log)[0]
    taught=pose(json.loads(txt))
    need(json.loads(ref)==cfg["operation"]["HMIRobotCatchTrayFromAGV"]["pos2"],"首个 IK 参考不是 Tray.pos2")
    R=taught[:3,:3]
    proposed=json.loads(re.findall(r'"p2": (\[.*?\]),  # recommended_offset',log)[-1])
    need(R[2,2]<-.9 and len(proposed)==3 and proposed[2]>0 and
         np.max(np.abs(R.T@(top-taught[:3,3])-proposed))<=.000501,"托盘工具偏置反算不符")
    error=math.dist(top-R@proposed,taught[:3,3])
    need(error<.1,"回代误差不合格")
    d=dict(phase="P2_PREVIEW_CANDIDATE",run=run.name,offset_p2=proposed,review=str(path),
           same_frame_error_mm=error,depth_m=depth,component_fraction=float(component.mean()),
           sha256=dict(script=SCRIPT_SHA,recipe=RECIPE_SHA,log=hashed(logdata),
                       mask=hashed(maskdata),depth=hashed(zdata),review=hashed(review),
                       image=hashed(image),segment=hashed(segment)))
    return run/"offset_p2.json",d

def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record",action="store_true",help="保存候选值并打开相应叠图核验")
    g.add_argument("--value",action="store_true",help="复核后输出偏置供 --offset-p2 使用")
    args=p.parse_args()
    need(hashed(read(ROOT/"run_rua_p1_p4.py"))==SCRIPT_SHA,"运行代码已更换，请核对版本")
    sys.path.insert(0,str(ROOT))
    import run_rua_p1_p4 as runner
    path,row=evaluate(ROOT,runner)
    if args.record:
        if not path.exists():
            with path.open("xb") as fp:
                fp.write((json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8"))
                fp.flush()
                os.fsync(fp.fileno())
    saved=json.loads(read(path))
    need(row==saved,"原始批次、代码或候选值已改变")
    value=",".join(f"{x:.3f}" for x in row["offset_p2"])
    if args.record:
        print("空托盘候选 offset_p2 (mm)",value,"同帧回代误差 (mm)",round(row["same_frame_error_mm"],6))
        print(path)
        print("请核对可拆卸托盘轮廓、中心与深度。若包含外围底座、截断或偏移，请停止，不执行下一条命令。")
        os.startfile(row["review"])
    else:
        print(value)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("未采用候选偏置",exc,file=sys.stderr)
        raise SystemExit(2)
