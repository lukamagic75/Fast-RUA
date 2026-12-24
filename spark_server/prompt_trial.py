"""Replay independent, immutable RGB-D frames through the original static Fast-RUA stack."""
from __future__ import annotations
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import argparse
import time
import numpy as np
from PIL import Image

R=Path(os.environ.get("FAST_RUA_ROOT","."))
D=Path(__file__).resolve().parent
DATA=R/".scratch/rua_1216"
REF=R/"runs/route_b_20261215/calibration/B-03-V2"
INDEX="1a56f6042ed246c13a476fb6f8fa06f5904a423ff65e2db4d06d118e03b542de"
BEFORE="7b427476ce5a317de4cfeae393642034ef12ed377b8871a2505a4f95333cac07"
RANDOM_SEED=42

def _digest(p:Path)->str:
    if p.is_symlink() or not p.is_file():
        raise ValueError(p.name)
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main()->None:
    """Use the original static task, one first click per frame, with no control or capture imports."""
    if not __debug__ or os.environ.get("ALLOW_MOTION")!="0" or not sys.flags.isolated or Path.cwd()!=R:
        raise RuntimeError("Require isolated observation-only workspace")
    assert _digest(REF/"before.sha256")==BEFORE and _digest(DATA/"input/index.json")==INDEX
    for line in (REF/"before.sha256").read_text().splitlines():
        h,p=line.split("  ",1)
        assert _digest(R/p)==h
    ledger=_digest(R/"EXPERIMENTS.csv")
    old=json.loads((REF.parent/"live/session.json").read_bytes())
    excluded={f["sha256"]["rgb.png"] for f in old["frames"]}
    sys.path[:0]=[str(R/"Fast-RUA/harness/src"),str(R/"scripts/wrist_calibration"),str(REF)]
    import static_wrist as sw
    from observations import Camera,DepthView
    sw.require_static()
    cfg=sw.CONFIG
    assert cfg["step_limit"]==0 and cfg["first_pixel_only"] and cfg["allow_motion"] is False
    assert cfg["vlm"]==sw.VLM=="http://127.0.0.1:18090/v1" and cfg["sam"]==sw.SAM_URL=="http://127.0.0.1:18300"
    os.environ["OPENAI_API_KEY"]="local-only"
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    data=json.loads((DATA/"input/index.json").read_bytes())
    assert len(set(i["rgb"] for i in data)-excluded)==len(data)==7
    for row in data:
        p=DATA/"input"/row["tag"]
        assert _digest(p/"rgb.png")==row["rgb"] and _digest(p/"depth.npy")==row["depth"]
    with sw.httpx.Client(trust_env=False,timeout=10) as client:
        g=client.get("http://127.0.0.1:18090/").raise_for_status().json()
        assert g["ready"] and g["model"]==sw.MODEL and g["upstream"]=="http://127.0.0.1:18080/v1/chat/completions"
        assert client.get(sw.SAM_URL+"/health").raise_for_status().json()["ok"]
    settings=sw.Settings(api_base=sw.VLM,model=sw.MODEL,api_key_file="",sam3_url=sw.SAM_URL,ladder=False,
                       responses=False,stream=False,max_turns=cfg["max_turns"],budget_s=cfg["budget_s"],
                       nudges=cfg["nudges"],jpeg_quality=cfg["jpeg_quality"],images_max=12,images_low=8)
    out=D/"trial"
    out.mkdir(mode=0o700)
    prompt=sw.PROMPT.replace('Select ONE pixel on the solid center of its fuselage between the rotors.',
        'Identify the complete airframe by its four rotors and two opposing rotor guards. '
        'Select ONE pixel well inside the solid central body strip that separates the two pairs of rotors. '
        'Avoid dark openings, rotor blades, thin lattice bars, fixtures, robot fingers, cables and the tray. '
        'If the UAV is absent, clipped by an image border or its solid center cannot be identified, finish as stuck without calling find.')
    assert prompt!=sw.PROMPT
    sw.PROMPT=prompt
    sw.save_json(out/'config.json',dict(instruction=prompt,base=cfg['instruction'],ledger=ledger,
        seed=RANDOM_SEED,model=g['model'],step_limit=0,script=_digest(Path(__file__)),index=INDEX))
    for i,row in enumerate(data+old['frames']):
        if i<len(data):
            tag=row['tag']
            p=DATA/'input'/tag
            depth=np.load(p/'depth.npy',allow_pickle=False)
            k=row['K']
            h=row['rgb']
        else:
            tag=row['id']
            assert tag==f'frame_{i-len(data):02d}'
            p=REF.parent/'live'/tag
            assert _digest(p/'aligned_z16.npy')==row['sha256']['aligned_z16.npy']
            depth=np.load(p/'aligned_z16.npy',allow_pickle=False).astype(np.float32)*old['depth_scale_m']
            k=old['color']['K']
            h=row['sha256']['rgb.png']
        assert _digest(p/'rgb.png')==h
        rgb=np.array(Image.open(p/'rgb.png').convert('RGB'))
        frame=out/tag
        frame.mkdir()
        view=DepthView("wrist",rgb,depth,Camera.from_cv("wrist",k,np.eye(4),640,480),
            np.zeros_like(depth,dtype=bool),frame_id=f"frame_{i if i<len(data) else i-len(data):02d}")
        session=sw.StaticWrist(view,frame)
        ep=sw.Episode(session,settings,frame/'harness')
        ep.run()
        result=ep.rec.dir/'result.json'
        obj=json.loads(result.read_text(),parse_constant=lambda _:None)
        pt=obj['verdict'].get('observation') or {}
        if pt.get('mask_sha256'):
            assert _digest(frame/'mask.png')==pt['mask_sha256']
        assert obj['step']==obj['step_limit']==0 and not session.refused
        assert 'pyrealsense2' not in sys.modules and 'mujoco' not in sys.modules
        sw.save_json(frame/'receipt.json',dict(tag=tag,rgb=h,point=pt,result=_digest(result),
            end=obj['end'],turns=obj['turns'],refused=session.refused,release=False))
        logging.warning('%s %s %s %s',tag,obj['end'],pt.get('status'),pt.get('uv'))
    assert _digest(R/'EXPERIMENTS.csv')==ledger
    sw.save_json(out/'lock.json',{str(f.relative_to(out)):_digest(f) for f in sorted(out.rglob('*')) if f.is_file()})

if __name__=='__main__':
    main()
