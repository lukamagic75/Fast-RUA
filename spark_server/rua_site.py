"""Fast-RUA 新批次单腕感知。只处理本地封存 RGB-D，默认不访问任何服务。"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("FAST_RUA_ROOT", "."))
BASE = ROOT / "runs/route_b_20261215/calibration"
OLD = BASE / "B-03-V2"
CAM = ROOT / "Fast-RUA/harness/config/fr3c_real.local.json"
KIT = ROOT / "scripts/wrist_calibration"
BATCHES = ROOT / "runs/rua_site_observation"
CONFIG_SHA = "21113213688605b88ff545c8d7359bec73bf30374552ad1c497bbd1b2aba7cec"
BEFORE_SHA = "7b427476ce5a317de4cfeae393642034ef12ed377b8871a2505a4f95333cac07"
RANDOM_SEED = 42
Json = dict[str, Any]


def _sha(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"原件缺失或为链接 {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> Json:
    return json.loads(path.read_bytes())


def _need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _preflight() -> Json:
    _need(os.getenv("ALLOW_MOTION") == "0" and sys.flags.isolated == 1, "需要 ALLOW_MOTION=0 和 -I")
    _need(Path.cwd() == ROOT and _sha(CAM) == CONFIG_SHA, "项目根目录或内参配置已变化")
    pins = OLD / "before.sha256"
    _need(_sha(pins) == BEFORE_SHA, "B-03-V2 来源清单不一致")
    for line in pins.read_text().splitlines():
        value, name = line.split("  ", 1)
        _need(_sha(ROOT / name) == value, f"来源变动 {name}")
    _need(_sha(KIT / "capture.py") == "52398b8d659de0600dc5efce900a70347c7ebe66b037447026f677985f223be4",
          "采集入口已变化")
    _need(_sha(KIT / "solve_offline.py") == "0c64b32241c7a042865c66584ba048ae97dcd9beba7cd7d0e691a4485b744b27",
          "标定入口已变化")
    cfg = _read(CAM)
    _need(cfg["ALLOW_MOTION"] == 0 and cfg["allow_motion"] is False and cfg["motion_authorized"] is False
          and cfg["mode"] == "observation_only" and cfg["control_rpc"] is None, "只允许离线观察")
    _need((ROOT / "EXPERIMENTS.csv").read_text().count("B-03-V2,") == 1, "先核账本")
    sys.path[:0] = [str(ROOT / "Fast-RUA/harness/src"), str(KIT), str(OLD)]
    return cfg


def _verify_session(folder: Path, pin: str, cfg: Json, *, archive: bool = False) -> list[Any]:
    import static_wrist as sw
    _need(folder.resolve() == folder and _sha(folder / "session.json") == pin, "路径或会话摘要不符")
    old = _read(BASE / "live/session.json")
    info = sw.profile(folder)
    cam, = cfg["cameras"]
    _need(cam["serial"] == info["serial"] and cam["K"] == info["color"]["K"]
          and cam["depth_scale_m"] == info["depth_scale_m"] and info["usb"].startswith("3."), "相机配置不符")
    _need([f["id"] for f in info["frames"]] == sw.CONFIG["frames"], "缺帧、重复或顺序错误")
    for key in ("color", "raw_depth", "aligned"):
        seq = [f[key]["number"] for f in info["frames"]]
        _need(all(a < b for a, b in zip(seq, seq[1:])), "帧号未递增")
    if not archive:
        previous = {f["sha256"]["rgb.png"] for f in old["frames"]}
        current = {f["sha256"]["rgb.png"] for f in info["frames"]}
        _need(len(current) == 3 and current.isdisjoint(previous), "拒绝历史图或重复帧")
    views = []
    for f in info["frames"]:
        frame = folder / f["id"]
        _need(frame.resolve() == frame and all(not (frame / name).is_symlink()
              for name in ("rgb.png", "aligned_z16.npy", "raw_z16.npy")), "拒绝链接")
        views.append(sw.read_view(folder, info, f["id"], sw.np.eye(4)))
    return views


def _observe(views: list[Any], out: Path, pin: str) -> None:
    import static_wrist as sw
    _need(sys.stdin.isatty() and sys.stdout.isatty() and not out.exists(), "需要前台和新输出目录")
    _need(input("仅对本批三帧做静态定位。输入 OBSERVE " + pin[:12] + " 确认\n") == "OBSERVE " + pin[:12], "未确认")
    _need("mujoco" not in sys.modules and "pyrealsense2" not in sys.modules, "禁止加载设备或模拟器")
    sw.require_static()
    cfg = sw.CONFIG
    _need(cfg["allow_motion"] is False and cfg["step_limit"] == 0 and cfg["first_pixel_only"] is True, "协议变化")
    random.seed(RANDOM_SEED)
    sw.np.random.seed(RANDOM_SEED)
    os.environ["OPENAI_API_KEY"] = "local-only"
    with sw.httpx.Client(trust_env=False, timeout=10) as client:
        gateway = client.get("http://127.0.0.1:18090/").raise_for_status().json()
        _need(gateway["ready"] and gateway["model"] == sw.MODEL
              and gateway["upstream"] == "http://127.0.0.1:18080/v1/chat/completions", "网关身份或状态异常")
        _need(client.get(sw.SAM_URL + "/health").raise_for_status().json()["ok"] is True, "SAM3 未就绪")
    st = sw.Settings(api_base=sw.VLM, model=sw.MODEL, api_key_file="", sam3_url=sw.SAM_URL, ladder=False,
                     responses=False, stream=False, max_turns=cfg["max_turns"], budget_s=cfg["budget_s"],
                     nudges=cfg["nudges"], jpeg_quality=cfg["jpeg_quality"], images_max=12, images_low=8)
    out.mkdir(mode=0o700)
    audit: Json = dict(mode="observation_only", base_xyz=None, release=False, motion_authorized=False,
                       session_sha256=pin, config_sha256=CONFIG_SHA, model=sw.MODEL, frames=[])
    for view in views:
        folder = out / view.frame_id
        folder.mkdir(mode=0o700)
        session = sw.StaticWrist(view, folder)
        ep = sw.Episode(session, st, folder / "harness")
        ep.run()
        _need(not session.refused, "模型请求超出感知范围，停止并保留原件")
        point = session.point or {}
        mask_ok = point.get("status") == "mask_returned" and point.get("includes_click") is True
        if mask_ok:
            _need(_sha(folder / "mask.png") == point["mask_sha256"], "掩码摘要不符")
        xyz = point.get("camera_xyz_m") if mask_ok and point.get("window_depth_m") and not point.get("depth_warning") else None
        level = "CAMERA_XYZ_ONLY" if xyz is not None else "MASK_ONLY" if mask_ok else "NO_VALID_MASK"
        item = dict(frame=view.frame_id, scope=level, observation=point, camera_xyz_m=xyz,
                    result_sha256=_sha(ep.rec.dir / "result.json"), release=False)
        sw.save_json(folder / "receipt.json", item)
        audit["frames"].append(item)
        logging.info("%s %s", view.frame_id, level)
    sw.save_json(out / "observation.json", audit)


def main() -> int:
    """检查离线依赖，按显式选项验证或定位新批次。

    Returns:
        0 表示当前检查或存档完成，2 表示拒绝或失败。任何退出码均不授予动作权限。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", help="新会话批次编号")
    parser.add_argument("--session-sha256", help="独立登记的 session.json SHA256")
    parser.add_argument("--perception-only", action="store_true", help="仅对新批次调用本机静态感知服务")
    args = parser.parse_args()
    cfg = _preflight()
    import static_wrist as sw
    _need(Path(sw.__file__).resolve() == OLD / "static_wrist.py", "感知模块路径不匹配")
    if args.batch is None and args.session_sha256 is None and not args.perception_only:
        views = _verify_session(BASE / "live", cfg["calibration_review"]["source_session_sha256"], cfg, archive=True)
        for view in views:
            sw.StaticWrist(view, Path.cwd()).start_pictures()
        logging.info("ARCHIVE_INPUT_CHECK_ONLY frames=%d inference=0 release=false", len(views))
        return 0
    _need(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.batch or "")), "缺少合法批次")
    _need(bool(re.fullmatch("[a-f0-9]{64}", args.session_sha256 or "")), "缺少独立会话摘要")
    batch = BATCHES / args.batch
    views = _verify_session(batch / "capture", args.session_sha256, cfg)
    logging.info("INPUT_CHECK_ONLY frames=%d release=false", len(views))
    if args.perception_only:
        _observe(views, batch / "perception", args.session_sha256)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError, EOFError) as exc:
        logging.error("STOP %s", type(exc).__name__)
        raise SystemExit(2) from exc
