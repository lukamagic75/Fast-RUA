"""从一个指定的 D435i 采集静态 RGB-D，不设相机选项，不调用机械臂。"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sys,os,cv2
from packet import validate,read,sha,encode,need
WIDTH,HEIGHT,FPS,WARMUP,SAMPLES,TIMEOUT_MS=640,480,30,30,3,6000
ALIGNMENT="align_depth_to_color"
def _parameters(profile: Any) -> dict[str, Any]:
    intr = profile.as_video_stream_profile().get_intrinsics()
    return {
        "image_size": [intr.width, intr.height],
        "K": [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
        "model": str(intr.model), "coeffs": list(intr.coeffs), "fps": profile.fps(),
        "format": str(profile.format()),
    }


def _stamp(frame: Any) -> dict[str, Any]:
    return {"number": frame.get_frame_number(), "timestamp_ms": frame.get_timestamp(),
            "domain": str(frame.get_frame_timestamp_domain())}


def capture(output: Path, serial: str) -> None:
    """保存原始深度、对齐深度、无损 RGB 和流参数。

    Args:
        serial: 当批独立核对的本机序号。
        output: 不存在的采集目录。目录包含完整的 session.json 才代表成功。
    """
    if sys.platform!="win32" or os.environ.get("ALLOW_MOTION")!="0" or not sys.stdin.isatty():
        raise PermissionError("refuse_live")
    need(serial.isdecimal() and input("仅限现场获准且旧流已释放。输入 STATIC RGBD 确认静态采集 ")=="STATIC RGBD","refuse_live")
    import pyrealsense2 as rs
    if output.exists():
        raise FileExistsError(output)
    ctx = rs.context()
    devices = [d for d in ctx.query_devices() if d.get_info(rs.camera_info.serial_number) == serial]
    if len(devices) != 1 or "D435I" not in devices[0].get_info(rs.camera_info.name).upper():
        raise RuntimeError("未找到唯一匹配的 D435i，终止")
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipe = rs.pipeline(ctx)
    active = pipe.start(config)
    data: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    try:
        dev = active.get_device()
        if dev.get_info(rs.camera_info.serial_number) != serial:
            raise RuntimeError("串号不符")
        cp = active.get_stream(rs.stream.color)
        dp = active.get_stream(rs.stream.depth)
        extr = dp.get_extrinsics_to(cp)
        session = {
            "serial": serial, "name": dev.get_info(rs.camera_info.name),
            "firmware": dev.get_info(rs.camera_info.firmware_version),
            "usb": dev.get_info(rs.camera_info.usb_type_descriptor),
            "allow_motion": False, "alignment": ALIGNMENT, "warmup_frames": WARMUP,
            "depth_scale_m": dev.first_depth_sensor().get_depth_scale(),
            "color": _parameters(cp), "depth": _parameters(dp),
            "T_color_depth": {"R": np.array(extr.rotation).reshape(3, 3, order="F").tolist(),
                              "t_m": list(extr.translation)},
        }
        align = rs.align(rs.stream.color)
        for _ in range(WARMUP):
            pipe.wait_for_frames(TIMEOUT_MS)
        for i in range(SAMPLES):
            frames = pipe.wait_for_frames(TIMEOUT_MS)
            stamped = datetime.now(timezone.utc).isoformat()
            original = frames.get_depth_frame()
            aligned = align.process(frames)
            cf, df = aligned.get_color_frame(), aligned.get_depth_frame()
            if not (cf and df and original):
                raise RuntimeError("不完整的 RGB-D 帧")
            if not session['usb'].startswith('3.'):
                raise ValueError('USB 3.x required')
            if i == 0:
                session["aligned"] = _parameters(df.profile)
            if _parameters(cf.profile) != session["color"] or _parameters(df.profile)["K"] != session["color"]["K"]:
                raise ValueError("彩色和对齐深度的坐标不一致")
            rgb = np.asanyarray(cf.get_data())[:, :, ::-1].copy()
            native = np.asanyarray(original.get_data()).copy()
            depth = np.asanyarray(df.get_data()).copy()
            if rgb.shape != (HEIGHT, WIDTH, 3) or depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.uint16:
                raise ValueError("帧尺寸或深度编码不符")
            info = {"id": f"frame_{i:02d}", "host_utc": stamped, "color": _stamp(cf),
                    "raw_depth": _stamp(original), "aligned": _stamp(df),
                    "nonzero": int(np.count_nonzero(depth)), "total": int(depth.size)}
            data.append((rgb, native, depth, info))
    finally:
        pipe.stop()
    save_frames(output,session,data)

def save_frames(output:Path,session:dict[str,Any],data:list[tuple[np.ndarray,np.ndarray,np.ndarray,dict[str,Any]]])->None:
    """Write the same native metadata and lossless arrays as the Spark reader expects."""
    need(len(data)==SAMPLES,'three frames required')
    output.mkdir(parents=True, mode=0o700)
    session["frames"] = []
    for i,(rgb,native,depth,info) in enumerate(data):
        need(info['id']==f'frame_{i:02d}' and rgb.dtype==np.uint8 and rgb.shape==(480,640,3)
             and all(a.shape==(480,640) and a.dtype==np.uint16 for a in (native,depth)),'frame')
        root = output / info["id"]
        root.mkdir()
        ok,buf=cv2.imencode('.png',rgb[:,:,::-1])
        need(ok,'PNG encoder')
        (root/'rgb.png').write_bytes(buf.tobytes())
        np.save(root / "raw_z16.npy", native, allow_pickle=False)
        np.save(root / "aligned_z16.npy", depth, allow_pickle=False)
        info["sha256"] = {f.name: sha(f.read_bytes()) for f in sorted(root.iterdir())}
        session["frames"].append(info)
        logging.info("%s, RGB %s / D %s, aligned nonzero %d/%d", info["id"],
                     info["color"]["number"], info["raw_depth"]["number"], info["nonzero"], info["total"])
    data_json=encode(session)
    pin=sha(data_json)
    (output/'session.json').write_bytes(data_json)
    validate(read(output),pin)
    (output/'session.json.sha256').write_text(pin+'  session.json\n',encoding='ascii')
    logging.info('static RGB-D only session_sha256=%s motion_write_count=0',pin)

def main()->None:
    """Default dry-run. Only a separately approved Windows static read can load the SDK."""
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--live',action='store_true')
    group.add_argument('--capture-static',type=Path,metavar='NEW_DIRECTORY')
    args=p.parse_args()
    if args.live:
        raise SystemExit("refuse_live")
    if args.capture_static is None:
        logging.warning('dry-run refuse_live=true camera_open=0 motion_write_count=0')
        return
    if sys.platform!='win32' or not sys.stdin.isatty():
        raise SystemExit('refuse_live')
    capture(args.capture_static,input('本机输入已复核的 D435i 序号 ').strip())

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    main()
