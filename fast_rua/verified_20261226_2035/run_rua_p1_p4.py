"""T005 单次前台任务。只在现场确认后连接设备，导入模块不加载任何现场依赖。"""
from __future__ import annotations

import argparse
from collections import deque
import struct
import hashlib
import importlib
import json
import logging
import math
import os
import queue
import sys
import threading
import time
import xmlrpc.client
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parent
BASE = Path.home() / "Downloads/smartfab_origin/smartfab/windows_file/SmartFab/webModbus"
DLL_DIR = BASE / "zlgcan/zlgcan_x64"
RECIPE = ROOT / "lib/recipe.json"
AGV_VIEW = ROOT / "poses/20261220_152243_26ad2345.json"
# 2026-12-22 16:54 的实测顶面和实机 AGV.pos2 FK 反算。仅为单帧初值。
# P3、P4 独立保存，原配方视觉抓取 pos2 为空，参考对应放置 pos2 的姿态。
TOOL_GRIP_OFFSET_MM = {
    "p1": [-14.215230750581227, -8.39004674436904, 157.4470945158363],
    "p2": [6.119747, -23.480955, 170.801371],  # 19:14 批次 RECENTER 后实抓反算，仍用每次实时视觉
    # 19:30 批次 P3 净顶面，回代 Curving.pos2 的基座 Z +2.500 mm。
    "p3": [-20.1231716394, -9.9170092938, 157.7795906465],
    "p4": [-34.617, 5.038, 152.539],
}
# 固定在基座系的放置修正。P3 的 2.5 mm 只加一次，并不改变空中实时抓取。
PLACE_OFFSET_MM = {"p2": [0.0, 0.0, 0.0], "p3": [0.0, 5.45, 2.5]}
PLACE_LIFTS_MM = {"p3": (35.0, 30.0, 25.0)}
# P2 放置只适配原传送带 pos2。在手指附近减小侧扫，不声称 Tool0 竖直。
TRAY_POS2_Q = (94.2944, -118.8355, -5.6899, -147.7375, 87.9556, -5.9444)
TRAY_PRE_Q = (94.2944, -111.8355, -7.1899, -144.2375, 87.9556, -5.9444)
TRAY_LIFT_Q = (94.2944, -104.8355, -8.6899, -140.7375, 87.9556, -5.9444)
# 仅用于抓高残差检查。目标仍由同帧视觉与工具偏置计算。
P3_GRASP_RAISE_MM = 2.5
TOP_BAND_M, MIN_TOP_PIXELS = .015, 100
# 由原 AGV 观察位微调，P2 现场控制器正解 Z=606.973 mm。P1 仍用原观察位。
P2_VIEW_DELTA_DEG = (3.33, 3.97, 0.0, -4.0, 4.0, -2.43)
MAX_XY_MM, MAX_Z_MM = 120.0, 30.0
MAX_IK_DELTA_DEG = 30.0
TOOL_Z_LIMIT = -0.9
DEFAULT_SPEED = 15.0  # MoveJ 速度按现场 SDK 使用 XML-RPC double
SETTLE_S, AIR_SETTLE_S = 0.5, 0.1
AIR_SUFFIXES = frozenset(("pos1", "pos1_shifted", "q_pre", "q_lift", "pos2_above", "pos3"))
WARMUP_FRAMES, MIN_WARMUP_FRAMES, LEGACY_WARMUP_FRAMES = 15, 8, 30
DARK_LUMA = 10
STOP_TIMEOUT_S = 1.0
OPEN_HALL = 20
FRAME_TTL_S = 120.0
MIN_DEPTH_M, MAX_DEPTH_M, DEPTH_SPREAD_M = .20, .40, .01
MIN_MASK, MAX_MASK, MIN_PIXELS = .03, .36, 20
CENTER_RADIUS_PX = 30
TRAY_MAX_MASK, TRAY_RADIUS_PX, TRAY_MAX_DEPTH_M = .55, 60, .45
TRAY_PROMPT = (
    "Locate the removable square black-and-gray drone tray (with two black foam pads and a central holder) "
    "on the AGV platform. Ignore the surrounding table, cables and robot fingers. "
    "Click strictly inside the center area of the removable square tray. Use the yellow grid spaced 80 pixels, "
    "640x480 original pixels, u right, v down. Use one robot.find call or stuck."
)
MAX_CAPTURES = 2
TASKS = {"p1": "AGV 飞机 → 雕刻机", "p2": "AGV 托盘 → 传送带",
         "p3": "雕刻机飞机 → 装配位", "p4": "装配位飞机 → 传送带"}
LOG = logging.getLogger("rua")
Row = dict[str, Any]
Vec = list[float]


class _Point(NamedTuple):
    q: Vec
    tcp: Vec


class _Placement(NamedTuple):
    lower: _Point
    above: _Point


class _TrayPlacement(NamedTuple):
    pre: _Point
    lower: _Point
    lift: _Point


def _need(ok: object, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def _pinned(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    _need(hashlib.sha256(data).hexdigest() == digest, f"文件与现场版本不一致 {path.name}")
    return data


def _offset(text: str) -> tuple[float, float, float]:
    try:
        parts = tuple(float(v) for v in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("工具偏置须为 tx,ty,tz（mm）") from exc
    if len(parts) != 3 or not all(map(math.isfinite, parts)) or parts[2] <= 0:
        raise argparse.ArgumentTypeError("工具偏置须为三个有限数值，tz 为正")
    return parts


def _tray_delta(text: str) -> tuple[float, float, float]:
    try:
        xyz = tuple(float(v) for v in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("P2 微调须为 dx,dy,dz") from exc
    if len(xyz) != 3 or not all(math.isfinite(v) and abs(v) <= 25 for v in xyz):
        raise argparse.ArgumentTypeError("P2 基座系微调每轴须在 ±25 mm 内")
    return xyz


def _place_delta(text: str) -> tuple[float, float, float]:
    try:
        xyz = tuple(map(float, text.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("放置偏置须为 dx,dy,dz（mm）") from exc
    if (len(xyz) != 3 or not all(map(math.isfinite, xyz))
            or math.hypot(*xyz[:2]) > 15.0 or abs(xyz[2]) > 10.0):
        raise argparse.ArgumentTypeError("基座放置偏置要求 XY 合量 ≤15 mm，|Z| ≤10 mm")
    return xyz


def _options(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--only", choices=TASKS, help="仅执行所选工序")
    parser.add_argument("--legacy-path", action="store_true", help="恢复 19:50 停靠顺序及全程 0.5 秒停稳")
    parser.add_argument("--warmup-frames", type=int, help="相机预热帧数，精简默认 15，原路线默认 30，最少 8")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="关节速度百分比，默认 15")
    parser.add_argument("--tray-hall", type=int, default=250, help="仅 P2 托盘的保护 Hall 位置，非力值")
    parser.add_argument("--return-agv", action="store_true", help="仅从传送带撤离位经初始位回 AGV 观察位，无手部或视觉连接")
    parser.add_argument("--preview-only", action="store_true", help="仅到观察位拍照测算，无下探或手部操作")
    parser.add_argument("--pause-at-p2-grasp", action="store_true", help="仅 --only p2，抓前另等一次回车")
    parser.add_argument("--p2-dxyz", type=_tray_delta, default=(0.,0.,0.), help="P2 pos2 基座系微调，毫米")
    parser.add_argument("--tool-offset", type=_offset, help="覆盖当前 --only 视觉工位，单位 mm")
    for task in TOOL_GRIP_OFFSET_MM:
        parser.add_argument("--offset-" + task, type=_offset, help="本站工具系 tx,ty,tz，毫米")
    parser.add_argument("--place-offset-p2", type=_place_delta, help="P2 使用已核对的关节过渡，仅允许 0,0,0")
    parser.add_argument("--place-offset-p3", type=_place_delta, help="P3 放置相对原 pos2 的基座偏置 dx,dy,dz（mm），替换默认值")
    for axis in "xyz":
        parser.add_argument("--d" + axis, type=float, default=0.0, help="视觉工位基座系微调量，单位 mm")
    # 兼容 PowerShell 中 --tool-offset -14,-8,157 和 --tool-offset=-14,-8,157。
    tokens = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(tokens)-2, -1, -1):
        if (tokens[i] in ("--p2-dxyz","--tool-offset","--offset-p1","--offset-p2","--offset-p3","--offset-p4",
                          "--place-offset-p2","--place-offset-p3")
                and tokens[i+1].startswith("-") and "," in tokens[i+1]):
            tokens[i:i+2] = [tokens[i] + "=" + tokens[i+1]]
    args = parser.parse_args(tokens)
    # 检查显式选项，避免把用户传入的默认值（如 15 帧）当成未传。
    if args.return_agv and any(token.partition("=")[0] not in ("--return-agv", "--speed")
                               for token in tokens if token.startswith("--")):
        parser.error("--return-agv 只能单独使用或与 --speed 同用")
    if args.warmup_frames is None:
        args.warmup_frames = LEGACY_WARMUP_FRAMES if args.legacy_path else WARMUP_FRAMES
    if args.warmup_frames < MIN_WARMUP_FRAMES:
        parser.error("--warmup-frames 至少为 8")
    if not 200 <= args.tray_hall <= 500:
        parser.error("--tray-hall 范围为 200–500")
    if args.pause_at_p2_grasp and (args.only != "p2" or args.preview_only):
        parser.error("--pause-at-p2-grasp 仅限 --only p2 实抓")
    if (args.preview_only or args.tool_offset is not None) and args.only not in TOOL_GRIP_OFFSET_MM:
        parser.error("--preview-only 和 --tool-offset 需指定 --only p1、p2、p3 或 p4")
    if args.only not in (None,"p2") and (any(args.p2_dxyz) or args.tray_hall != 250):
        parser.error("托盘微调仅适用于 P2 或全段")
    if args.only == "p2" and any((args.dx,args.dy,args.dz)):
        parser.error("P2 位置微调请用 --p2-dxyz")
    args.place_offsets = {}
    for task, default in PLACE_OFFSET_MM.items():
        requested = getattr(args, "place_offset_" + task)
        if requested is not None and (args.return_agv or args.only not in (None, task)):
            parser.error("放置偏置只能用于对应的放置工位或全段")
        args.place_offsets[task] = tuple(default) if requested is None else requested
    if any(args.place_offsets["p2"]):
        parser.error("P2 关节过渡点仅与原传送带落点配套，不能改变落点")
    args.offsets = {}
    for task, default in TOOL_GRIP_OFFSET_MM.items():
        opt = getattr(args, "offset_" + task)
        if opt is not None and args.only not in (None, task):
            parser.error("工位偏置与 --only 不一致")
        if task == args.only and args.tool_offset is not None:
            if opt is not None:
                parser.error("同一工位不能重复指定偏置")
            opt = args.tool_offset
        selected = opt if opt is not None else default
        args.offsets[task] = None if selected is None else tuple(selected)
    if not 10 <= args.speed <= 30:
        parser.error("--speed 仅允许 10 到 30")
    if not all(math.isfinite(v) for v in (args.dx, args.dy, args.dz)):
        parser.error("微调量必须是有限数")
    return args


def _setup(args: argparse.Namespace, stack: ExitStack) -> tuple[Any, Row, dict[str, Vec]]:
    _need(sys.platform == "win32" and sys.maxsize > 2**32 and sys.stdin.isatty()
          and sys.stdout.isatty(), "仅限现场 Windows x64 前台终端")
    import msvcrt

    sys.dont_write_bytecode = True
    lock = stack.enter_context((ROOT / "active.lock").open("a+b"))
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    _pinned(BASE / "robot_transfer_final.py",
            "ecc034735f7033643a98da1c1d4f6b5dd3177888ba69329c3cbd277b9433ff53")
    cfg = json.loads(_pinned(RECIPE, "5d3829cbff71d9f9ee92243587344788da15171b29ec373b5c90b8cc7905d9f6"))
    _pinned(BASE / "canfdHand.py", cfg["dependency_sha256"]["canfdHand.py"])
    if args.only in (None, "p2") and not (args.preview_only or args.return_agv):
        _need(args.offsets["p2"] is not None, "缺少空托盘视觉偏置，请先完成 P2 预览标定")
    _pinned(ROOT / "rua_direct_006.py", "69a17200be08112fe8d97efc83042b510c0475626806e9ae5a99a10516062d72")
    _pinned(ROOT / "vision_link.py", "2f78d32fb0519040e37c57e4ab5fef388b70585d0b69dd50c79e6241c2b93bd1")
    for name in ("zlgcan.dll", "kerneldlls/USBCANFD.dll"):
        _need((DLL_DIR / name).is_file(), f"缺少 {DLL_DIR / name}")
    stack.enter_context(os.add_dll_directory(str(DLL_DIR)))
    sys.path.insert(0, str(BASE))
    stack.callback(sys.path.remove, str(BASE))
    b = importlib.import_module("robot_transfer_final")
    _need(Path(b.__file__).resolve() == BASE / "robot_transfer_final.py", "B 目录不符")
    cfg["motion"].update(joint_speed_percent=float(args.speed), linear_speed_percent=min(float(args.speed), 15.0), settle_s=SETTLE_S)
    b.validate_config(cfg)
    views = dict(cfg["observation"])
    if args.only in (None, "p1", "p2"):
        view = json.loads(_pinned(AGV_VIEW, "f8a5513765d952b8165560fe6972213dfb5b578abe4f3cf41529eb64cea7a4b1"))
        _need(view["stationary_ok"] and view["host"] == cfg["robot_ip"], "AGV 观察位不匹配")
        views[b.ACTION_SEQUENCE[0]] = b.vector(view["jt_cur_pos"], 6, "AGV 观察位")
        b.check_joints(views[b.ACTION_SEQUENCE[0]], cfg["limits"])
        if not args.return_agv and args.only in (None, "p2"):
            views[b.ACTION_SEQUENCE[2]] = _p2_view(views[b.ACTION_SEQUENCE[0]])
            b.check_joints(views[b.ACTION_SEQUENCE[2]], cfg["limits"])
    return b, cfg, views


def _p2_view(agv: Vec) -> Vec:
    return [a + d for a, d in zip(agv, P2_VIEW_DELTA_DEG, strict=True)]


def _hand_diagnosis(data: bytes) -> tuple[str, str]:
    """021S 说明书 §5.7 与 commondef.h 的电机错误枚举。仅解释前六字节。"""
    if data[:1] == b"\xff":
        return "fatal", "OVER_HEAT"
    if data[:1] != b"\xee":
        return "other", "非 EE 帧"
    if len(data) < 6:
        return "unknown", "截断的电机错误"
    bitmap, codes = data[1], data[2:6]
    if not bitmap and not any(codes):
        return "status", "无错误位"
    names = {1:"CRT_ERROR", 2:"VTG_ERROR", 4:"OVER_HEAT", 8:"MOT_BLOCK", 16:"MOT_ERROR"}
    fields = []
    for i, code in enumerate(codes):
        if bitmap & (1 << i) or code:
            detail = "|".join(label for bit, label in names.items() if bit & code)
            fields.append(f"M{i+1}={code:#04x}({detail})")
    marked = sum(1 << i for i,x in enumerate(codes) if x)
    if any(code & 0x17 for code in codes):
        level = "fatal"
    elif bitmap == marked and bitmap and all(x in (0,8) for x in codes):
        level = "block"
    else:
        level = "unknown"
    return level, " ".join(fields) or "未识别"


class _HandTrace:
    """单接收线程的同帧三指状态。无设备查询、无后台控制写入。"""
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.rows = deque(maxlen=320)
        self.fault = ""
        self.block = 0
        self.clear_ack = 0
        self.clear_ids = [0,0,0]
        self.last_alarm = ""

    def feed(self, ident: int, data: bytes, stamp: int, err: int = 0) -> None:
        with self.lock:
            if err:
                self.fault = "CAN 总线错误"
            elif ident == 0x601:
                level, text = _hand_diagnosis(data)
                self.last_alarm = text
                if level in ("fatal","unknown"):
                    self.fault = text
                elif level == "block":
                    self.block = stamp
            elif ident == 0x81 and data[:2] == b"\x03\xa4":
                if len(data) < 5 or data[2] not in (1,2,3) or data[3:5] != b"\x00\x01":
                    self.fault = "清错应答与实测 021S 成功帧不符"
                else:
                    self.clear_ids[data[2]-1] = stamp
                    self.clear_ack = stamp
            elif ident == 0x281 and len(data) >= 40:
                values = tuple(struct.unpack_from("<ihhhh",data,4+i*12) for i in range(3))
                self.rows.append((stamp,values))

    def since(self, after: int = 0) -> list:
        with self.lock:
            return [r for r in self.rows if r[0] > after]

    def current(self) -> tuple:
        _need(not self.fault, self.fault)
        with self.lock:
            _need(bool(self.rows), "缺三指实测反馈")
            stamp, values = self.rows[-1]
        _need(0 <= time.monotonic_ns()-stamp <= 150_000_000, "三指实测反馈过期")
        return values

    def wait_clear(self, stamp: int, check: Any) -> None:
        until = time.monotonic() + 1.
        while time.monotonic() < until:
            check()
            self.current()
            with self.lock:
                if min(self.clear_ids) > stamp and len(self.rows) >= 2 and self.rows[-2][0] > self.clear_ack:
                    return
            time.sleep(.01)
        raise RuntimeError("未确认清错应答及后续新帧，不重发")

    def settled(self, stamp: int, check: Any, target: int | None, tolerance: int = 20) -> tuple:
        """等待最新连续反馈，允许负载导致抓取 Hall 未到指令值。"""
        until = time.monotonic()+3.
        while time.monotonic() < until:
            check()
            self.current()
            seq = self.since(stamp)[-4:]
            if len(seq) == 4 and seq[-1][0]-seq[0][0] >= 50_000_000:
                groups = list(zip(*(r[1] for r in seq)))
                if all(max(x[0] for x in g)-min(x[0] for x in g) <= 4 and
                       all((abs(x[0]-target) <= tolerance if target is not None else x[0] >= 80)
                           and abs(x[1]) <= 3 for x in g) for g in groups):
                    return seq[-1][1]
            time.sleep(.01)
        raise RuntimeError("未收到连续稳定的三指目标反馈，不重发")


def _settle_seconds(label: str, legacy_path: bool) -> float:
    """只缩短明确列出的空中过渡点，未知点仍使用完整等待。"""
    air = label == "initial_pose" or label.rsplit(".", 1)[-1] in AIR_SUFFIXES
    return AIR_SETTLE_S if air and not legacy_path else SETTLE_S


class _Station:
    """将现场 954 字节反馈供给 B.CheckedRobot，独立监听阻塞 MoveJ 期间的报警。"""

    def __init__(self, b: Any, cfg: Row, folder: Path) -> None:
        self.b, self.cfg, self.folder = b, cfg, folder
        self.legacy_path = False
        self.run_tasks: tuple[str, ...] = ()
        self.p4_follows = False
        self.warmup_frames = WARMUP_FRAMES
        self.SDK_state, self.reconnect_flag = True, False
        self.robot_state_pkg: Any = None
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.can_fault = threading.Event()
        self.hand_fault = threading.Event()
        self.hand_ready = threading.Event()
        self.trace = _HandTrace()
        self.hand_phase = ""
        self.can_frames: queue.SimpleQueue[tuple | None] = queue.SimpleQueue()
        self.audit_label = "startup"
        self.gate = threading.Lock()
        self.fault = ""
        self.hand: Any = None
        self.vision: Any = None
        self.rx: Any = None
        self.frame_stamp = 0.0
        self.placements: dict[str, _Placement | _TrayPlacement] = {}
        self.url = f"http://{cfg['robot_ip']}:20003"
        station = self

        class Transport(b.OneShotTransport):
            """取消后即使 TCP 连接刚刚建立也不再提交请求。"""

            def send_content(self, connection: Any, request_body: bytes) -> None:
                """仅为请求提交持锁，等待控制器响应时允许独立停机。"""
                if connection.sock is None:
                    connection.connect()
                with station.gate:
                    station.check()
                    connection.sock.settimeout(STOP_TIMEOUT_S)
                    super().send_content(connection, request_body)
                    connection.sock.settimeout(self.timeout)

        rpc = xmlrpc.client.ServerProxy(self.url, transport=Transport(cfg["motion"]["rpc_timeout_s"]))
        self.arm = b.CheckedRobot(self, cfg, rpc)

    def check(self) -> None:
        """一旦中止，拒绝后续的机械臂与手部写入。"""
        _need(not self.cancelled.is_set(), self.fault or "任务已中止")
        _need(not self.can_fault.is_set(), "CAN 总线错误帧")
        _need(not self.hand_fault.is_set(), self.trace.fault or "DexHand 设备错误反馈")

    def _audit_hand(self, stamp: int, ident: int, payload: bytes, direction: str,
                    result: bool | None = None) -> None:
        """与告警共用异步写盘线程。电流和 Hall 记录不代表测得的夹力。"""
        self.can_frames.put(("sample", stamp, ident, payload, direction, self.audit_label,
                             self.hand_phase, getattr(self.robot_state_pkg, "frame_cnt", None),
                             result, time.monotonic_ns()))

    def _log_can_frames(self, stream: Any) -> None:
        """记录主机单调时钟和发送调用时间，接收线程无文件 I/O。"""
        while (record := self.can_frames.get()) is not None:
            if record[0] == "sample":
                if stream is not None:
                    _, stamp, ident, data, direction, step, phase, frame, ok, observed = record
                    try:
                        row = dict(ns=stamp, direction=direction, can_id=ident, step=step,
                                   hand=phase, arm_frame=frame, observed_ns=observed)
                        if direction == "tx":
                            row.update(driver_ok=ok, payload_hex=data.hex())
                        elif ident == 0x281 and len(data) >= 40:
                            row["hall_speed_current_temp_angle"] = [
                                struct.unpack_from("<ihhhh",data,4+i*12) for i in range(3)]
                        else:
                            row["payload_hex"] = data.hex()
                        stream.write(json.dumps(row, ensure_ascii=False, separators=(",",":")) + "\n")
                    except (OSError, ValueError, TypeError) as exc:
                        LOG.error("手部旁路日志写入失败 %s，保留主日志和报警", type(exc).__name__)
                        stream = None
                continue
            stamp, ident, err, kind, size, data = record
            level, detail = _hand_diagnosis(data)
            LOG.log(logging.ERROR if err or level in ("fatal","unknown") else logging.WARNING,
                    "手部原始帧 can_id=%#x err=%d t_ns=%d kind=%s len=%d hex=%s %s %s",
                    ident, err, stamp, kind, size, data.hex(), level, detail)

    def stop(self, reason: str) -> None:
        """锁存故障，分开请求轨迹停止及点动停止，不发手部命令。"""
        with self.gate:
            if self.cancelled.is_set():
                return
            self.fault = reason
            self.cancelled.set()
            self.SDK_state = False
        LOG.error("中止，保持当前手部状态。%s", reason)
        if self.rx is None:
            return
        for method in ("StopMotion", "ImmStopJOG"):
            try:
                transport = self.b.OneShotTransport(STOP_TIMEOUT_S)
                proxy = xmlrpc.client.ServerProxy(self.url, transport=transport)
                self.b.CheckedRobot(self, self.cfg, proxy).call(method)
                LOG.warning("%s 已应答，须在现场确认实际停稳", method)
            except (Exception, KeyboardInterrupt) as exc:
                LOG.critical("%s 未确认，请使用硬件急停。%s", method, type(exc).__name__)

    def _receive(self) -> None:
        deadline = time.monotonic() + self.cfg["motion"]["state_timeout_s"]
        try:
            while not self.done.wait(0.005) and not self.cancelled.is_set():
                self.check()
                _need(not self.rx.error, "FR3C 状态连接异常")
                if self.hand is not None:
                    _need(self.hand._rx_error is None, "手部接收线程异常")
                    if self.hand_ready.is_set() and not self.done.is_set():
                        _need(self.hand._motion_is_ready() or self.done.is_set(), "灵巧手连接或电机反馈中断")
                batch = self.rx.drain_packets()
                self.rx.drain_chunks()
                for record in batch:
                    p = record["packet"]
                    for k in ("main_code", "sub_code", "EmergencyStop", "collisionState",
                              "safety_stop0_state", "safety_stop1_state", "tool", "user"):
                        _need(p[k] == 0, f"FR3C {k}={p[k]}")
                    _need(p["robot_state"] in (1, 2) and p["program_state"] in (1, 2)
                          and p["rbtEnableState"] == 1 and p["robot_mode"] == 1,
                          f"模式或使能异常 robot_state={p['robot_state']} program_state={p['program_state']} "
                          f"rbtEnableState={p['rbtEnableState']} robot_mode={p['robot_mode']} "
                          f"motion_done={p.get('motion_done')} frame={p['frame_cnt']} "
                          f"ns={record['metadata']['receive_time']['value']}")
                    self.b.check_joints(p["jt_cur_pos"], self.cfg["limits"])
                if batch:
                    last = batch[-1]
                    pkg = SimpleNamespace(**last["packet"])
                    if pkg.frame_cnt != getattr(self.robot_state_pkg, "frame_cnt", None):
                        stamp = last["metadata"]["receive_time"]["value"] / 1e9
                        deadline = stamp + self.cfg["motion"]["state_timeout_s"]
                        _need(time.monotonic() <= deadline, "FR3C 反馈过期")
                        self.robot_state_pkg = pkg
                _need(time.monotonic() <= deadline, "FR3C 反馈中断")
        except Exception as exc:
            self.stop(f"反馈异常 {type(exc).__name__} {exc}")

    def _disconnect_hand(self) -> None:
        if self.hand is not None and not self.hand.disconnect():
            LOG.error("灵巧手连接未确认关闭")

    def connect(self, stack: ExitStack, *, preview: bool = False) -> None:
        """预览仅连接机械臂反馈和视觉，不实例化手部驱动。"""
        import dump_pose

        _need(Path(dump_pose.__file__).resolve() == ROOT / "dump_pose.py", "状态读取器来源不符")
        self.check()
        self.rx = dump_pose.receiver()
        stack.callback(self.rx.close)
        self.rx.start()
        monitor = threading.Thread(target=self._receive, name="FR3C", daemon=True)
        monitor.start()
        stack.callback(monitor.join)
        if preview:
            stack.callback(self.done.set)
            self.arm.require_idle()
            return
        stack.callback(self.done.set)  # 初始化途中异常也必须先结束监控
        import canfdHand
        _need(Path(canfdHand.__file__).resolve() == BASE / "canfdHand.py", "灵巧手驱动来源不符")
        # LIFO 先通知监控退出，再关闭手、排空原始帧，最后才等可能在停机 RPC 中的监控。
        audit_stream = stack.enter_context((self.folder / "hand_trace.jsonl").open(
            "x", encoding="utf-8", buffering=1))
        writer = threading.Thread(target=self._log_can_frames, args=(audit_stream,), name="CAN-log", daemon=True)
        writer.start()
        stack.callback(writer.join)
        stack.callback(self.can_frames.put, None)
        stack.callback(self._disconnect_hand)
        stack.callback(self.done.set)
        self.arm.require_idle()
        station = self

        class Hand(canfdHand.HandClient):
            """继承现场驱动，急停后封锁后续 CAN 写入。"""

            def _enable_realtime_feedback(self) -> bool:
                with station.gate:
                    station.check()
                    return super()._enable_realtime_feedback()

            def _request_firmware_version(self) -> None:
                with station.gate:
                    station.check()
                    super()._request_firmware_version()

            def _handle_feedback_frame(self, frame: Any, frame_kind: str = "UNKNOWN") -> None:
                stamp = time.monotonic_ns()
                n = frame.len if frame_kind == "CANFD" else frame.can_dlc
                payload = bytes(frame.data[:n])
                if frame.err or (not frame.rtr and not frame.eff and
                                 (frame_kind == "CANFD" or frame.can_id != 0x281)):
                    station.trace.feed(frame.can_id,payload,stamp,int(frame.err))
                    if not frame.err and frame.can_id in (0x281,0x381,0x81,0x601):
                        station._audit_hand(stamp, int(frame.can_id), payload, "rx")
                if frame.err or frame.can_id == 0x600 + self.sys_id:
                    if frame.err:
                        station.can_fault.set()
                    if station.trace.fault:
                        station.hand_fault.set()
                    station.can_frames.put((stamp,frame.can_id,int(frame.err),frame_kind,n,payload))
                    return
                super()._handle_feedback_frame(frame, frame_kind)

            def _send_canfd_command(self, can_id: int, payload: bytes) -> bool:
                with station.gate:
                    station.check()
                    stamp = time.monotonic_ns()
                    result = None
                    try:
                        result = super()._send_canfd_command(can_id, payload)
                        return result
                    finally:
                        station._audit_hand(stamp,can_id,bytes(payload),"tx",result)

            def clear_errors(self) -> bool:
                # B 的 _move_three_fingers 在正常抓/放前调用此处，每次只调用一次。
                station.check()
                _need(station.hand_phase in ("grip","release"), "未授权的清错阶段")
                station.trace.current()
                stamp = time.monotonic_ns()
                _need(super().clear_errors(), "B 清错请求未完整发出，不重发")
                station.trace.wait_clear(stamp,station.check)
                LOG.info("清错逐指应答与后续三指反馈已收 %s，独立核对实际动作",station.trace.clear_ids[:])
                return True

            def reset(self) -> bool:
                """适配 B.init_hand，只核对空手反馈，不清错、不发复位或张手指令。"""
                pos = station.b.hand_positions(self)
                LOG.info("启动 Hall %s，允许 ±%d，仅核对反馈", pos, OPEN_HALL)
                _need(pos and len(pos) == 3 and all(abs(x) <= OPEN_HALL for x in pos),
                      "三指未处于张开位，保留原状退出")
                station.check()
                return True

        self.check()
        self.hand = Hand()
        self.arm.require_idle()
        self.check()
        self.b.init_hand(self.hand)
        self.trace.current()
        self.hand_ready.set()
        self.check()
        LOG.info("已通过 B 初始化，启动阶段未下发复位、清错或手指运动指令")

    def move(self, label: str, q: Vec) -> Row:
        """保留 B 的双帧到位和停稳轮询，单次运动使用独立的等待配置。"""
        self.check()
        self.audit_label = label
        settle_s = _settle_seconds(label, self.legacy_path)
        LOG.info("MoveJ %s %s，settle_s=%.1f", label, q, settle_s)
        original = self.arm.motion
        try:
            self.arm.motion = dict(original, settle_s=settle_s)
            self.arm.move_j(q)
        finally:
            self.arm.motion = original
        state = self.arm.require_idle()
        LOG.info("%s 已停稳，TCP %s", label, state["tcp"])
        return state

    def _verify_endpoint(self, expected: _Point) -> None:
        """采用同一份新鲜停稳反馈，核对 TCP、姿态和实际构型。"""
        import numpy as np

        self.check()
        state = self.arm.require_idle()
        motion = self.cfg["motion"]
        now = state["tcp"]
        delta = self.b.pose_matrix(now)[:3, :3].T @ self.b.pose_matrix(expected.tcp)[:3, :3]
        angle = math.degrees(math.acos(float(np.clip((np.trace(delta)-1)/2, -1, 1))))
        dq = max(abs(a-b) for a,b in zip(state["joint"], expected.q, strict=True))
        dist = math.dist(now[:3], expected.tcp[:3])
        LOG.info("放置段停稳复核 TCP=%s，位置差 %.4f mm，姿态差 %.4f°，最大单轴差 %.4f°",
                 now, dist, angle, dq)
        _need(dist <= motion["tcp_tolerance_mm"] and angle <= motion["orientation_tolerance_deg"]
              and dq <= motion["joint_tolerance_deg"], "放置段实际位置、姿态或构型与计划不符")
        self.check()

    def vertical(self, label: str, start: _Point, end: _Point) -> None:
        """固定 XY 和工具姿态，用原版单次 RPC 发送无偏移、不圆滑的笛卡尔直线。"""
        _need(start.tcp[:2] == end.tcp[:2] and start.tcp[3:] == end.tcp[3:]
              and 0.0 < abs(end.tcp[2]-start.tcp[2]) <= 50.000001, "非竖直放置段")
        motion = self.cfg["motion"]
        speed = float(motion["linear_speed_percent"])
        _need(10.0 <= speed <= 15.0 and self.cfg["tool"] == self.cfg["user"] == 0,
              "直线速度或工具号、工件号不符")
        q = self.b.vector(end.q, 6, "放置关节")
        self.b.check_joints(q, self.cfg["limits"])
        tcp = self.b.vector(end.tcp, 6, "放置 TCP")
        self._verify_endpoint(start)
        self.audit_label = label
        LOG.info("MoveL %s，基座 ΔZ=%+.3f mm，目标 %s，速度 %.1f%%", label,
                 tcp[2]-start.tcp[2], tcp, speed)
        self.arm.call("MoveL", q, tcp, 0, 0, speed, 0.0, 100.0, -1.0, 0, [0.0]*4, 0, 0, [0.0]*6)
        self.arm.wait_target(tcp, joint=False)
        time.sleep(_settle_seconds(label, getattr(self, "legacy_path", False)))
        self._verify_endpoint(end)

    def fingers(self, command: str, target: int = 0) -> None:
        """只在指定静止点调用一次 B 的保护 Hall 动作，不在故障后自动重试。"""
        _need(command in ("grip","release"), "手部动作错误")
        self.arm.require_idle()
        self.check()
        if command == "grip":
            _need(self.hand.get_grip_hall_value() == target, "实际 Hall 设定与本段不符")
        _need(self.b.wait_hand_ready(self.hand), "手部未就绪")
        self.trace.current()
        stamp = time.monotonic_ns()
        self.hand_phase = command
        try:
            self.check()
            LOG.info("%s 目标 Hall=%d",command,target)
            _need(getattr(self.hand,command)() is True, "手部指令未确认，不重发")
            after = time.monotonic_ns()
            values = self.trace.settled(after, self.check, 0 if command == "release" else None)
            LOG.info("%s 后三指 Hall 和电流 %s，温度 %s", command,
                     [(p,c) for p,_,c,_,_ in values], [t for _,_,_,t,_ in values])
            if command == "grip" and values[0][2] == 0 and all(v[2] != 0 for v in values[1:]):
                LOG.warning("F1 电流为 0 mA、F2/F3 有电流，注意检查单指侧接触和对中")
        finally:
            self.hand_phase = ""
            LOG.info("%s 三指连续反馈 (ns, [Hall,速度,电流,温度,角度原值]) %s",
                     command,self.trace.since(stamp))
        self.check()

    def fk(self, q: Vec) -> Vec:
        """读取工位真实正解，使用 Tool0/User0、毫米和度。"""
        # Match Robot.py GetForwardKin: XML-RPC requires six doubles even for integer-valued joints.
        q = self.b.vector(q, 6, "FK joint")
        self.b.check_joints(q, self.cfg["limits"])
        reply = self.arm.call("GetForwardKin", q)
        return self.b.vector(reply[1:], 6, "FK")

    def ik(self, tcp: Vec, ref_q: Vec, *, optional: bool = False) -> Vec | None:
        """用示教关节求解，按各轴实际角差检查构型，可选候选点无解时由调用者选择同类备选。"""
        import numpy as np

        tcp = self.b.vector(tcp, 6, "视觉目标")
        ref_q = self.b.vector(ref_q, 6, "参考关节")
        self.b.check_joints(ref_q, self.cfg["limits"])
        self.check()
        # 直接使用 OneShotTransport 的平铺线协议，避免 SDK 外层断线重试。
        result = self.arm.rpc.GetInverseKinRef(0, tcp, ref_q)
        self.check()
        reply = [result] if type(result) is int else result
        _need(isinstance(reply, (list, tuple)) and reply and type(reply[0]) is int, "IK 返回格式异常")
        LOG.info("GetInverseKinRef code=%s，目标 %s，参考关节 %s", reply[0], tcp, ref_q)
        if optional and reply[0] == 112:
            LOG.warning("当前候选点无逆解 (112)")
            return None
        _need(reply[0] == 0, f"GetInverseKinRef 失败 {reply[0]}")
        q = self.b.vector(reply[1:], 6, "IK")
        jump = max(abs(x - y) for x, y in zip(q, ref_q, strict=True))
        LOG.info("IK %s，最大单轴偏差 %.4f°", q, jump)
        outside = any(not lo <= x <= hi for x, (lo, hi) in zip(q, self.cfg["limits"]["joint_deg"], strict=True))
        if optional and (jump > MAX_IK_DELTA_DEG or outside):
            LOG.warning("当前候选点超构型或关节限位")
            return None
        _need(jump <= MAX_IK_DELTA_DEG, f"抓取构型偏离参考关节 {jump:.4f}°，拒抓")
        self.b.check_joints(q, self.cfg["limits"])
        actual = self.fk(q)
        rot = self.b.pose_matrix(tcp)[:3, :3].T @ self.b.pose_matrix(actual)[:3, :3]
        deg = math.degrees(math.acos(float(np.clip((np.trace(rot) - 1) / 2, -1, 1))))
        motion = self.cfg["motion"]
        _need(math.dist(tcp[:3], actual[:3]) <= motion["tcp_tolerance_mm"]
              and deg <= motion["orientation_tolerance_deg"], "逆解回算不符")
        return q


def _capture(s: _Station, rua: Any) -> tuple[Any, Any, Any, Row, float]:
    """复用现场相机参数，从同一条 FR3C 反馈流读取拍摄前后的 TCP。"""
    import cv2
    import numpy as np
    import pyrealsense2 as rs

    with rua.v.color_lock():
        cams = [d for d in rs.context().query_devices() if "D435I" in d.get_info(rs.camera_info.name).upper()]
        _need(len(cams) == 1, "D435i 数量异常")
        serial = cams[0].get_info(rs.camera_info.serial_number)
        rua.v.camera_id(serial)
        settings = rs.config()
        settings.enable_device(serial)
        for stream, fmt in [(rs.stream.color, rs.format.bgr8), (rs.stream.depth, rs.format.z16)]:
            settings.enable_stream(stream, 640, 480, fmt, 30)
        pipe = rs.pipeline()
        profile = pipe.start(settings)
        try:
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            align = rs.align(rs.stream.color)
            for _ in range(s.warmup_frames):
                s.check()
                pipe.wait_for_frames(5000)
            before = s.arm.require_idle()
            pipe.wait_for_frames(5000)
            pair = pipe.wait_for_frames(5000)
            stamp = time.monotonic()
            frames = align.process(pair)
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            _need(color and depth and depth.get_frame_number() == pair.get_depth_frame().get_frame_number(),
                  "未取得同帧对齐深度")
            intr = color.profile.as_video_stream_profile().get_intrinsics()
            _need(not any(intr.coeffs) and scale > 0 and intr.fx > 0 and intr.fy > 0, "内参或深度比例异常")
            rgb = cv2.cvtColor(np.asanyarray(color.get_data()), cv2.COLOR_BGR2RGB)
            raw_z = np.asanyarray(depth.get_data()).copy()
            after = s.arm.require_idle()
        finally:
            pipe.stop()
    _need(rgb.shape == (480, 640, 3) and raw_z.shape == (480, 640) and raw_z.dtype == np.uint16, "帧格式异常")
    luma = float(np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
    LOG.info("相机预热 %d 帧，灰度中位数 %.1f/255", s.warmup_frames, luma)
    _need(luma > DARK_LUMA, "腕图过暗，停止本次识别")
    _need(rua.close(before["tcp"], after["tcp"], .3, .3)
          and rua.dp.delta(before["joint"], after["joint"]) <= .05, "拍照期间机器人位姿变化")
    k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
    np.save(rua.DIR / "aligned_z16.npy", raw_z, allow_pickle=False)
    LOG.info("相机 K=%s，深度比例=%s，拍摄 TCP=%s", k.tolist(), scale, before["tcp"])
    return rgb, raw_z * scale, k, before, stamp


class _DepthUnavailable(RuntimeError):
    """仅在当前深度不足时允许原位重拍。"""


def _body_center(mask: Any, uv: list[int], task: str = "p1") -> tuple[Any, tuple[float, float]]:
    """9B 只选物体；填孔只用于拟合外轮廓。返回原始未填孔分量和亚像素中心。"""
    import cv2
    import numpy as np
    from scipy.ndimage import binary_fill_holes, label

    u, v = uv
    _need(mask.ndim == 2 and 0 <= u < mask.shape[1] and 0 <= v < mask.shape[0],
          "首点或掩码越界")
    labels, _ = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    selected = int(labels[v, u])
    _need(selected > 0, "9B 提示点未命中原始掩码，禁止用填孔补命中")
    component = labels == selected
    upper = TRAY_MAX_MASK if task == "p2" else MAX_MASK
    _need(MIN_MASK <= component.mean() <= upper, "9B 所在连通域面积异常")
    _need(MIN_MASK <= mask.mean() <= upper, "掩码面积异常")
    top, left = bool(mask[0].any()), bool(mask[:, 0].any())
    bottom, right = bool(mask[-1].any()), bool(mask[:, -1].any())
    LOG.info("%s 掩码占比 %.4f，连通域占比 %.4f，触边 上=%s 左=%s 下=%s 右=%s",
             task, mask.mean(), component.mean(), top, left, bottom, right)
    _need(not (top or left or bottom or right), "掩码截断，必须看清目标完整轮廓")
    filled = binary_fill_holes(component).astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    _need(len(contours) == 1, "目标外轮廓不唯一")
    center, size, _ = cv2.minAreaRect(contours[0])
    _need(min(size) > 0 and all(math.isfinite(x) for x in center)
          and cv2.pointPolygonTest(contours[0], center, False) >= 0, "目标几何中心无效")
    return component, center


def _top_center(z: Any, component: Any, center: tuple[float, float],
                k: Any, camera_to_base: Any) -> tuple[Any, tuple[float, float]]:
    """相机斜视时先按基座竖直方向计算深度，再筛选同一顶面。仅供无人机使用。"""
    import cv2
    import numpy as np
    from scipy.ndimage import binary_fill_holes

    _need(z.ndim == 2 and z.shape == component.shape, "顶面深度尺寸错误")
    y, x = np.nonzero(component & np.isfinite(z) & (z >= MIN_DEPTH_M) & (z <= MAX_DEPTH_M))
    # 对每条像素射线消除观察位倾角。这里不使用任何示教位置或固定桌面高度。
    kx, ky, kz = -camera_to_base[2, :3] @ np.linalg.inv(k)
    vertical = z[y, x] * (kx*x + ky*y + kz)
    _need(np.isfinite(vertical).all() and np.all(vertical > 0), "顶面投影方向异常")
    disk = (x-center[0])**2 + (y-center[1])**2 <= CENTER_RADIUS_PX**2
    local = vertical[disk]
    samples = local if local.size >= MIN_PIXELS else vertical
    if samples.size:
        depth_p20 = float(np.percentile(samples, 20))
        keep = np.abs(vertical - depth_p20) <= TOP_BAND_M + 1e-12
        count = int(keep.sum())
        if count >= MIN_TOP_PIXELS:
            top_component = np.zeros_like(component, dtype=bool)
            top_component[y[keep], x[keep]] = True
            # 镂空和无效深度会把顶面分成数片。仅拟合时填孔，测深不补点。
            filled = binary_fill_holes(top_component).astype(np.uint8)
            points = cv2.findNonZero(filled)
            pixel, size, _ = cv2.minAreaRect(points)
            _need(min(size) > 0 and all(map(math.isfinite, pixel)) and
                  cv2.pointPolygonTest(cv2.convexHull(points), pixel, False) >= 0,
                  "顶面轮廓退化")
            LOG.info("顶面竖直深度 P20=%.6f m，±15 mm 保留 %d/%d，原中心 (%.3f,%.3f)，顶面中心 (%.3f,%.3f)",
                     depth_p20, count, len(x), *center, *pixel)
            return top_component, pixel
    else:
        count = 0
    LOG.warning("顶面有效点 %d 少于 %d，回退原连通域，仍须通过实测深度检查", count, MIN_TOP_PIXELS)
    return component, center


def _pick_depth(z: Any, component: Any, center: tuple[float, float], task: str = "p1") -> float:
    """只在未填孔的同一分量采样。先筛中心圆，再取 P20 周围 10 mm 内点中位数。"""
    import numpy as np

    _need(z.ndim == 2 and component.shape == z.shape, "深度与掩码尺寸不一致")
    y, x = np.ogrid[:z.shape[0], :z.shape[1]]
    tray = task == "p2"
    radius = TRAY_RADIUS_PX if tray else CENTER_RADIUS_PX
    target = component & np.isfinite(z) & (z >= MIN_DEPTH_M) & (z <= (TRAY_MAX_DEPTH_M if tray else MAX_DEPTH_M))
    disk = (x - center[0])**2 + (y - center[1])**2 <= radius**2
    local = z[target & disk]
    for use_all in (False, True):
        values = z[target] if use_all else local
        if values.size < MIN_PIXELS:
            if not use_all:
                continue
            raise _DepthUnavailable(f"同一实心分量仅有 {values.size} 个有效深度")
        p20 = float(np.percentile(values, 20))
        inliers = values[np.abs(values - p20) <= DEPTH_SPREAD_M]
        if inliers.size >= MIN_PIXELS:
            break
        if not tray or use_all:
            raise _DepthUnavailable(f"P20 周围内点不足 {inliers.size}/{values.size}")
    depth = float(np.median(inliers))
    LOG.info("顶面范围=%s，圆内=%d，有效=%d，内点=%d，P20=%.6f m，depth_top=%.6f m",
             "未填孔全分量" if use_all else f"中心半径{radius}px", local.size, values.size,
             inliers.size, p20, depth)
    return depth


def _select_p2_mask(rua: Any, masks: list, uv: list[int], rgb: Any) -> tuple[bytes, Any]:
    """按 SAM3 顺序保留首个完整托盘，记录所有候选，包括触边和残缺轮廓。"""
    import cv2
    import numpy as np
    from scipy.ndimage import label

    first = chosen = None
    u, v = uv
    for i, item in enumerate(masks[:8]):
        try:
            png, mask = rua.decode(item)
            score = item["score"]
        except (KeyError, TypeError, ValueError, cv2.error) as exc:
            LOG.warning("p2 候选 idx=%d 解码拒绝 %s", i, exc)
            continue
        if i == 0:
            first = png, mask
        labels, _ = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        hit = int(labels[v, u]) if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] else 0
        comp = labels == hit if hit else np.zeros_like(mask, dtype=bool)
        area = int(mask.sum())
        frac, comp_frac = area / mask.size, float(comp.mean())
        edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        x = y = short = long = float("nan")
        if hit:
            (x, y), sides, _ = cv2.minAreaRect(cv2.findNonZero(comp.astype(np.uint8)))
            short, long = sorted(sides)
        try:
            _need(score >= .50, "分数不足")
            _need(.16 <= comp_frac <= .28 and frac <= .28, "面积异常")
            _need(short >= 225 and long <= 335, "托盘边长异常")
            _body_center(mask, uv, "p2")
        except RuntimeError as exc:
            decision = str(exc)
        else:
            if chosen is None:
                chosen = (i, png, mask)
                decision = "选中"
            else:
                decision = "合格备选"
        LOG.info("p2 候选 idx=%d score=%.4f area=%d mask_frac=%.6f comp_frac=%.6f "
                 "min_side=%.2f max_side=%.2f edge=%s center=(%.3f,%.3f) %s",
                 i, score, area, frac, comp_frac, short, long, edge, x, y, decision)
    if chosen is None:
        if first is not None:
            rua.write("mask.png", first[0])
        rua.review(rgb, first[1] if first is not None else np.zeros(rgb.shape[:2], bool),
                   uv, {"pixel": None})
        raise _DepthUnavailable("未找到完整 P2 托盘，拒绝抓取")
    LOG.info("p2 采用 SAM3 masks[%d]", chosen[0])
    return chosen[1], chosen[2]


def _surface(s: _Station, task: str, observation: Row) -> Vec:
    """深度不可用或 P2 未找到完整托盘时原位重拍一次，每次用独立目录、RGB-D、RUA 和 SAM3 结果。"""
    for attempt in range(1, MAX_CAPTURES + 1):
        s.check()
        folder = s.folder / task
        if attempt > 1:
            _need(s.vision.close(observation["tcp"], s.arm.require_idle()["tcp"]), "重拍前观察位变化")
            folder = folder / f"retry_{attempt - 1}"
        folder.mkdir()
        s.vision.DIR = folder
        try:
            return _surface_once(s, task, observation)
        except _DepthUnavailable as exc:
            if attempt == MAX_CAPTURES:
                raise
            LOG.warning("%s %s，原位重拍一次", task, exc)
    raise RuntimeError("拍摄次数配置错误")


def _surface_once(s: _Station, task: str, observation: Row) -> Vec:
    """仅使用本次已对齐图像与对应 TCP，返回基座系顶面毫米坐标。"""
    import numpy as np

    rua = s.vision
    s.check()
    rgb, z, k, before, stamp = _capture(s, rua)
    _need(rua.close(observation["tcp"], before["tcp"]), "拍摄偏离观察位")
    body = rua.request(rua.grid(rgb))
    text = body["messages"][-1]["content"][-1]
    if task == "p2":
        text["text"] = TRAY_PROMPT
    else:
        station = {"p1": "AGV tray", "p3": "engraving fixture", "p4": "assembly fixture"}[task]
        text["text"] = (f"Locate the complete PINK small drone on the {station}. Ignore blue drones and other objects. "
                        "Click strictly inside the solid central body strip between the two pairs of propellers. "
                        "Avoid holes, grilles, blades, fixtures and fingers. Use the yellow grid spaced 80 pixels, "
                        "640x480 original pixels, u right, v down. Use one robot.find call or stuck.")
    s.check()
    uv = rua.parse(rua.remote("find", body))
    raw = rgb.tobytes()
    key = hashlib.sha256(b"480x640:" + raw).hexdigest()
    s.check()
    image = rua.remote("image", dict(shape=[480, 640], rgb_b64=rua.b64(raw)))
    _need(image["image_id"] == key, "SAM3 图像不一致")
    s.check()
    result = rua.remote("segment", dict(image_id=key, points=[uv], labels=[1], max_masks=8, min_score=0.0))
    if task == "p2":
        png, mask = _select_p2_mask(rua, result.get("masks") or [], uv, rgb)
    else:
        _need(result.get("masks"), "SAM3 未返回分割")
        png, mask = rua.decode(result["masks"][0])
    rua.write("mask.png", png)
    ext = np.array(s.cfg["camera_in_tool_m"], dtype=float)
    ext[:3, 3] *= 1000
    camera_to_base = s.b.pose_matrix(before["tcp"]) @ ext
    try:
        component, pixel = _body_center(mask, uv, task)
        if task in ("p1", "p3", "p4"):
            component, pixel = _top_center(z, component, pixel, k, camera_to_base)
        depth = _pick_depth(z, component, pixel, task)
    except RuntimeError:
        rua.review(rgb, mask, uv, {"pixel": None})
        raise
    # 绿圈只在绘图时取整；反投影始终用未取整的矩形中心及本次对齐深度。
    rua.review(rgb, component, uv, {"pixel": [round(v) for v in pixel]})
    u, v = pixel
    LOG.info("%s 9B 提示点 %s，外轮廓中心 (%.3f, %.3f)，中心减首点 (%+.3f, %+.3f) px",
             task, uv, u, v, u - uv[0], v - uv[1])
    pc = np.linalg.solve(k, [u, v, 1]) * depth * 1000
    base = camera_to_base @ np.append(pc, 1.0)
    hint = np.linalg.solve(k, [*uv, 1]) * depth * 1000
    LOG.info("%s 同一 depth_top 下中心减首点的基座差 mm %s", task,
             (camera_to_base[:3, :3] @ (pc - hint)).tolist())
    _need(rua.close(before["tcp"], s.arm.require_idle()["tcp"]) and time.monotonic() - stamp < FRAME_TTL_S,
          "识别过期或观察位变化")
    s.frame_stamp = stamp
    LOG.info("%s 首点 %s，采用像素 %s，深度 %.6f m，相机系 mm %s", task, uv, pixel, depth, pc.tolist())
    return base[:3].tolist()


def _grasp_goal(s: _Station, task: str, taught: Vec, top: Vec, args: argparse.Namespace) -> Vec:
    """视觉顶面中心减工具系刚体偏置。示教只提供抓取姿态和偏差检查基准。"""
    import numpy as np

    rotation = s.b.pose_matrix(taught)[:3, :3]
    _need(rotation[2, 2] < TOOL_Z_LIMIT, "示教工具 Z 轴未向下，拒抓")
    point = np.asarray(top, dtype=float)
    selected = args.offsets[task]
    if args.preview_only:
        reference = np.array(taught[:3], dtype=float)
        if task == "p3":
            reference[2] += P3_GRASP_RAISE_MM
        candidate = (rotation.T @ (point - reference)).tolist()
        LOG.info('"%s": [%.3f, %.3f, %.3f],  # recommended_offset (mm)', task, *candidate)
        if task == "p2" and selected is None:
            selected = [round(v, 3) for v in candidate]
            LOG.info("P2 首次预览仅验算本帧拟合与逆解。无独立偏差证据，未写入参数。")
    _need(selected is not None, "本站无工具偏置")
    offset = np.asarray(selected, dtype=float)
    _need(offset.shape == (3,) and np.isfinite(offset).all() and offset[2] > 0, "工具偏置无效")
    raw = (point - rotation @ offset).tolist()
    adjust = args.p2_dxyz if task == "p2" else (args.dx, args.dy, args.dz)
    goal = [v + delta for v, delta in zip(raw, adjust, strict=True)]
    LOG.info("%s 工具偏置 %s mm，raw[2]=%.3f mm，taught[2]=%.3f mm，dz=%+.3f mm，goal[2]=%.3f mm",
             task, offset.tolist(), raw[2], taught[2], adjust[2], goal[2])
    LOG.info("%s 顶面 %s，工具 Z %s，示教位置 %s", task, top, rotation[:, 2].tolist(), taught[:3])
    for name, xyz in (("raw", raw), ("goal", goal)):
        dx, dy, dz = (xyz[i] - taught[i] for i in range(3))
        dxy = math.hypot(dx, dy)
        LOG.info("%s %s %s，(dX,dY,dZ)=(%+.3f,%+.3f,%+.3f) mm，dXY=%.3f mm",
                 task, name, xyz, dx, dy, dz, dxy)
        _need(dxy <= MAX_XY_MM, f"{name} 水平偏差超过 {MAX_XY_MM:g} mm，拒抓")
        _need(abs(dz) <= MAX_Z_MM, f"{name} 高度偏差超过 {MAX_Z_MM:g} mm，拒抓")
    return goal


def _approach(s: _Station, pos1: Vec, ref: Vec, goal: Vec) -> Vec:
    # P1 与 P2 的 pos1_shifted 使用完整 XYZ 差，保留 pos1 的示教姿态。
    above = s.fk(pos1)
    shifted = [above[i] + goal[i] - ref[i] for i in range(3)] + above[3:]
    q = s.ik(shifted, pos1, optional=True)
    if q is None:
        LOG.warning("仅抓取预抓点回退到原 pos1")
    return q or pos1


def _check_lift(s: _Station) -> None:
    """退至首个避障点停稳后，取一个新的同帧 0x281 样本作空夹筛查。"""
    stamp = time.monotonic_ns()
    until = time.monotonic() + 1.
    while time.monotonic() < until:
        s.check()
        if s.trace.since(stamp):
            values = s.trace.current()
            _need(len(values) == 3, "缺提起后的三指反馈")
            pairs = [(v[0],v[2]) for v in values]
            LOG.info("提起后空夹检查 (Hall, mA) %s", pairs)
            if all(pos >= 235 and abs(cur) <= 20 for pos, cur in pairs):
                if getattr(s, "current_task", None) == "p2":
                    _confirm_p2_lift(s, pairs)
                else:
                    LOG.warning("疑似空夹 (Hall, mA) %s；仅凭该帧无法判断持载，继续执行", pairs)
            return
        time.sleep(.005)
    raise RuntimeError("未收到提起后的新三指反馈，未前往放置位")


def _confirm_p2_lift(s: _Station, pairs: list) -> None:
    """仅在 P2 首次撤离后疑似空夹时等待现场确认，不自动松爪。"""
    import msvcrt

    while msvcrt.kbhit():
        msvcrt.getwch()
        s.check()
        s.trace.current()
    LOG.warning("P2 疑似空夹 (Hall, mA) %s。确认托盘已夹稳后按 Enter 继续转运，其他键中止并保持手势。", pairs)
    while not msvcrt.kbhit():
        s.check()
        s.trace.current()
        time.sleep(.025)
    _need(msvcrt.getwch() == chr(13), "操作员取消 P2 转运，保持当前手势")
    s.check()
    s.arm.require_idle()
    s.trace.current()
    s.check()
    LOG.info("P2 已人工确认持载并复核停稳，继续转运")


def _p2_pause(s: _Station, target: Vec) -> None:
    """仅 P2 的可选人工对位检查。等待时继续处理取消和现场故障。"""
    import msvcrt

    while msvcrt.kbhit():
        msvcrt.getwch()
    LOG.info("托盘抓取位已停稳。请从防护区外核对对位和净空。按 Enter 合爪，其他键取消。")
    while not msvcrt.kbhit():
        s.check()
        s.trace.current()
        time.sleep(.025)
    _need(msvcrt.getwch() == chr(13), "操作员取消 P2，未合爪")
    s.check()
    now = s.arm.require_idle()
    _need(max(abs(a-b) for a,b in zip(now["joint"],target,strict=True)) <=
          s.cfg["motion"]["joint_tolerance_deg"], "待确认期间已离开 P2 抓取位")
    _need(all(abs(v[0]) <= OPEN_HALL for v in s.trace.current()), "手部未处于开位")


def _start_route(s: _Station, obs: Row, view: Vec) -> Row:
    """首站大角度起步先经配方初始位。路径净空由现场核对。"""
    def delta(a: Vec, b: Vec) -> float:
        return max(abs(x-y) for x, y in zip(a, b, strict=True))
    gap = delta(obs["joint"], view)
    initial = s.cfg["initial_pose"]
    LOG.info("首个观察位最大单轴差 %.3f°", gap)
    if gap > 45.0:
        prior = delta(obs["joint"], initial)
        LOG.info("经 initial_pose 起步，两段最大单轴差 %.3f°、%.3f°", prior, delta(initial, view))
        if prior > .05:
            return s.move("initial_pose", initial)
    return obs


def _return_agv(s: _Station, views: dict[str, Vec]) -> None:
    keys = s.b.ACTION_SEQUENCE
    first = views[keys[0]]
    obs = s.arm.require_idle()
    last = s.cfg["operation"][keys[7]]["pos1"]
    expected = (last, s.cfg["initial_pose"], first)
    _need(any(max(abs(a-b) for a,b in zip(obs["joint"],q,strict=True)) <= .5 for q in expected),
          "回位起点与传送带 pos1、初始位及观察位均不符")
    s.fk(first)
    obs = _start_route(s, obs, first)
    if max(abs(a-b) for a,b in zip(obs["joint"],first,strict=True)) > .05:
        obs = s.move("AGV.observation", first)
    LOG.info("AGV 观察位已停稳，最大单轴差 %.5f°，未接手或相机",
             max(abs(a-b) for a,b in zip(obs["joint"],first,strict=True)))


def _tray_plan(s: _Station, offset: tuple[float, ...]) -> _TrayPlacement:
    """P2 保持落点不变，只读正解核对关节过渡点。不对该放置路线调用逆解。"""
    import numpy as np

    key = s.b.ACTION_SEQUENCE[3]
    dest = s.cfg["operation"][key]
    _need(tuple(dest["pos2"]) == TRAY_POS2_Q and tuple(offset) == (0., 0., 0.),
          "P2 关节过渡与原传送带落点不匹配")
    points = []
    heights = []
    for name, q in (("pos2", dest["pos2"]), ("q_pre", TRAY_PRE_Q), ("q_lift", TRAY_LIFT_Q)):
        joint = s.b.vector(list(q), 6, name)
        s.b.check_joints(joint, s.cfg["limits"])
        tcp = s.fk(joint)
        tip = (s.b.pose_matrix(tcp) @ np.array([0., 0., 220., 1.]))[:3]
        LOG.info("P2 %s FK %s，220 mm 工具轴参考点 %s", name, tcp, tip.tolist())
        points.append(_Point(joint, tcp))
        heights.append(float(tip[2]))
    low, pre, lift = points
    _need(low.tcp[2] < pre.tcp[2] < lift.tcp[2] and heights[0] < heights[1] < heights[2],
          "P2 关节过渡高度顺序异常")
    _need(abs(heights[1]-heights[0]-44.709) <= 1. and abs(heights[2]-heights[0]-91.136) <= 1.,
          "P2 工具轴参考点高度与已核实正解不符")
    LOG.info("P2 原落点不变，q_pre 和 q_lift 参考点分别抬高 %.3f 和 %.3f mm",
             heights[1]-heights[0], heights[2]-heights[0])
    return _TrayPlacement(pre, low, lift)


def _place_plan(s: _Station, task: str, offset: tuple[float, ...]) -> _Placement:
    """在观察、接手、抓取前核验整条竖直段。候选均无解时禁止退回原斜撤。"""
    _need(task in PLACE_LIFTS_MM and len(offset) == 3 and all(map(math.isfinite, offset))
          and math.hypot(*offset[:2]) <= 15.0 and abs(offset[2]) <= 10.0, "放置偏置越界")
    key = s.b.ACTION_SEQUENCE[5]
    dest = s.cfg["operation"][key]
    ref = dest["pos2"]
    taught = s.fk(ref)
    target = [a+b for a,b in zip(taught[:3], offset, strict=True)] + taught[3:]
    low = s.ik(target, ref)
    _need(low is not None, f"{task} 放置位无逆解")
    for dz in PLACE_LIFTS_MM[task]:
        high = target.copy()
        high[2] += dz
        LOG.info("%s 放置偏置 %s mm，预放上抬 %.1f mm，准备核对逆解", task, offset, dz)
        q = s.ik(high, ref, optional=True)
        if q is None:
            continue
        # 每段不超过 10 mm。校验同一支路，实际执行仍为单次 MoveL。
        n = math.ceil(dz / 10.0)
        previous = low
        for i in range(1, n+1):
            sample = target.copy()
            sample[2] += dz*i/n
            qi = q if i == n else s.ik(sample, ref, optional=True)
            if qi is None or max(abs(a-b) for a,b in zip(previous,qi,strict=True)) > MAX_IK_DELTA_DEG:
                LOG.warning("%s 放置线段内部无解或构型不连续", task)
                break
            previous = qi
        else:
            LOG.info("%s 放置预检通过，pos2_place=%s，pos2_above=%s，高差 %.1f mm",
                     task, target, high, dz)
            return _Placement(_Point(low, target), _Point(q, high))
    raise RuntimeError(f"{task} 放置上方 {PLACE_LIFTS_MM[task]} mm 无可用垂直路径，禁止斜撤")


def _preflight(s: _Station, tasks: tuple[str, ...], views: dict[str, Vec],
               args: argparse.Namespace) -> dict[str, _Placement | _TrayPlacement]:
    """仅使用 FK/IK，未连接手部或相机，禁止在部分工序已执行后才发现固定放置点无解。"""
    if "p2" in tasks:
        view = views[s.b.ACTION_SEQUENCE[2]]
        tcp = s.fk(view)
        LOG.info("P2_VIEW 关节 %s，FK %s", view, tcp)
        _need(tcp[2] >= 600.0, "P2_VIEW FK 高度不足 600 mm")
    if args.preview_only:
        return {}
    plans: dict[str, _Placement | _TrayPlacement] = {}
    if "p2" in tasks:
        plans["p2"] = _tray_plan(s, args.place_offsets["p2"])
    if "p3" in tasks:
        plans["p3"] = _place_plan(s, "p3", args.place_offsets["p3"])
    return plans


def _p3_height(s: _Station, taught: Vec, goal: Vec, placement: _Placement,
               args: argparse.Namespace) -> float:
    """以 17:49 成功样本换算本版基准。小幅视觉残差只用于核对，不重复加到放置 Z。"""
    baseline = taught[2] + P3_GRASP_RAISE_MM
    residual = goal[2] - baseline
    dz_grasp = max(-5.0, min(5.0, residual))
    LOG.info("p3 抓取基准 Z=%.4f，实时 Z=%.4f，原始残差=%+.4f，dz_grasp=%+.4f mm，"
             "放置固定 Z 修正=%+.3f mm，放置 Z=%.4f mm，不叠加视觉噪声",
             baseline, goal[2], residual, dz_grasp, args.place_offsets["p3"][2], placement.lower.tcp[2])
    _need(math.isfinite(residual) and abs(residual) <= 5.0, "P3 抓高残差超出 ±5 mm，无法确认装配位余量")
    return dz_grasp


def _place(s: _Station, task: str, place: str, dest: Row,
           plan: _Placement | _TrayPlacement | None) -> None:
    _need((task == "p2" and isinstance(plan, _TrayPlacement)) or
          (task == "p3" and isinstance(plan, _Placement)) or
          (task in ("p1", "p4") and plan is None), "工序与放置预检不符")
    direct_entry = task == "p3" and not getattr(s, "legacy_path", False)
    direct_exit = direct_entry and getattr(s, "p4_follows", False)
    if not direct_entry:
        s.move(place + ".pos1", dest["pos1"])
    if isinstance(plan, _TrayPlacement):
        s.move(place + ".q_pre", plan.pre.q)
        s._verify_endpoint(plan.pre)
        s.move(place + ".pos2", plan.lower.q)
        s._verify_endpoint(plan.lower)
        s.fingers("release")
        s.move(place + ".q_lift", plan.lift.q)
        s._verify_endpoint(plan.lift)
    elif isinstance(plan, _Placement):
        s.move(place + ".pos2_above", plan.above.q)
        s.vertical(place + ".pos2_place", plan.above, plan.lower)
        s.fingers("release")
        s.vertical(place + ".pos2_above", plan.lower, plan.above)
    else:
        s.move(place + ".pos2", dest["pos2"])
        s.fingers("release")
    # 单站必须在垂直抬升并核验端点后，继续退至配方 pos3。
    if not direct_exit:
        retreat = "pos3" if task == "p3" else "pos1"
        s.move(place + "." + retreat, dest[retreat])


def _pair(s: _Station, task: str, views: dict[str, Vec], args: argparse.Namespace) -> None:
    s.current_task = task
    s.legacy_path = args.legacy_path
    s.p4_follows = (task == "p3" and args.only is None
                    and getattr(s, "run_tasks", ()) == ("p1", "p2", "p3", "p4"))
    s.warmup_frames = args.warmup_frames
    keys = s.b.ACTION_SEQUENCE
    index = 2 * tuple(TASKS).index(task)
    pick, place = keys[index:index + 2]
    op = s.cfg["operation"]
    source, dest = op[pick], op[place]
    plan = None
    if not args.preview_only and task in PLACE_OFFSET_MM:
        plan = s.placements[task]
        _need(plan is not None, "缺少本段预检")
    approach = source["pos1"]
    LOG.info("开始 %s %s", task, TASKS[task])
    # 先校验参考点 FK。失败时不移动，已在同一观察位时不重复下发。
    ref = op[{"p1": keys[0], "p2": keys[2], "p3": keys[1], "p4": keys[5]}[task]]["pos2"]
    taught = s.fk(ref)
    obs = s.arm.require_idle()
    if task == (args.only or "p1"):
        obs = _start_route(s, obs, views[pick])
    if (s.vision.dp.delta(obs["joint"], views[pick]) <= .05
            and s.vision.close(obs["tcp"], s.fk(views[pick]), 1., 1.)):
        LOG.info("已核对观察位关节和 TCP，跳过重复 MoveJ")
        if not args.legacy_path:
            time.sleep(SETTLE_S)
            s.check()
    else:
        obs = s.move(pick + ".observation", views[pick])
    top = s.b.vector(_surface(s, task, obs), 3, "本次目标顶面")
    if task == "p2" and args.preview_only:
        _need(s.ik(taught, ref) is not None, "Tray.pos2 无逆解")
        LOG.info("p2 Tray.pos2 GetInverseKinRef 通过")
    goal = _grasp_goal(s, task, taught, top, args)
    if task == "p3" and plan is not None:
        _p3_height(s, taught, goal, plan, args)
    grasp = s.ik(goal + taught[3:], ref)
    _need(grasp is not None, "无抓取逆解")
    if task in ("p1", "p2"):
        approach = _approach(s, approach, taught, goal)
    pre_tcp = s.fk(approach)
    if args.preview_only:
        LOG.info("%s 抓取 GetInverseKinRef 通过，goal Z=%.3f mm", task, goal[2])
        points = [("pos1_shifted" if approach != source["pos1"] else "pos1", approach, pre_tcp)]
        if task == "p4":
            points.append(("pos3", source["pos3"], s.fk(source["pos3"])))
        for name, q, tcp in points:
            LOG.info("%s %s Z=%.3f mm，高于目标=%s，Z-goal[2]=%+.3f mm",
                     task, name, tcp[2], tcp[2] > goal[2], tcp[2] - goal[2])
            _need(s.ik(tcp, q) is not None, f"{name} 无逆解")
            LOG.info("%s %s GetInverseKinRef 通过", task, name)
    _need(pre_tcp[2] > goal[2], "预抓高度不高于目标")
    if args.preview_only:
        LOG.info("%s 预览结束，保留观察位，不下探、不操作手。叠图 %s", task, s.vision.DIR / "review.png")
        return
    _need(time.monotonic() - s.frame_stamp < FRAME_TTL_S, "接近前识别超时")
    s.move(pick + (".pos1" if approach == source["pos1"] else ".pos1_shifted"), approach)
    _need(time.monotonic() - s.frame_stamp < FRAME_TTL_S, "下探前识别超时")
    s.move(pick + ".ik_grasp", grasp)
    if task == "p2":
        if args.pause_at_p2_grasp:
            _p2_pause(s, grasp)
        _need(s.hand.set_grip_hall_value(args.tray_hall), "托盘 Hall 设置失败")
        try:
            s.fingers("grip", args.tray_hall)
        finally:
            # 驱动只修改进程内下次抓取的设定，无 CAN 写入，不改变当前手势。
            _need(s.hand.set_grip_hall_value(250), "未能还原飞机 Hall 设定")
    else:
        s.fingers("grip", 250)
    shifted = task in ("p1", "p2") and approach != source["pos1"]
    if shifted:
        s.move(pick + ".pos1_shifted", approach)
        _check_lift(s)
    if not shifted or args.legacy_path:
        retreat = "pos3" if task == "p4" else "pos1"
        s.move(pick + "." + retreat, source[retreat])
    if not shifted:
        _check_lift(s)
    _place(s, task, place, dest, plan)
    if task == "p1" and args.legacy_path:
        for name in ("pos1", "pos2"):
            s.move("RECENTER." + name, op[s.b.RECENTER][name])
    LOG.info("%s 程序段结束", task)


def _execute(s: _Station, tasks: tuple[str, ...], views: dict[str, Vec], args: argparse.Namespace) -> None:
    with ExitStack() as devices:
        try:
            if args.return_agv:
                s.legacy_path = True  # 独立回位流程始终沿用封箱节拍。
                s.connect(devices, preview=True)
                _return_agv(s, views)
                s.check()
                return
            s.run_tasks = tasks
            s.placements = _preflight(s, tasks, views, args)
            # 仅使用 006 的图像和远端协议函数，不运行旧会话入口。
            import pyrealsense2
            import rua_direct_006 as rua

            _need(Path(rua.__file__).resolve() == ROOT / "rua_direct_006.py", "视觉接口来源不符")
            s.vision = rua
            s.check()
            rua.pre()
            s.connect(devices, preview=args.preview_only)
            for task in tasks:
                s.check()
                _pair(s, task, views, args)
            s.check()
        except (Exception, KeyboardInterrupt) as exc:
            s.stop(f"{type(exc).__name__} {exc}")
            if exc.__cause__ is not None:
                cause = exc.__cause__
                LOG.error("底层异常 %s，code=%s，详情=%r", type(cause).__name__,
                          getattr(cause, "faultCode", getattr(cause, "errno", None)), cause)
            raise


def main(argv: list[str] | None = None) -> int:
    """执行一次前台授权的选定流程。

    Args:
        argv: 命令行参数，省略时取当前进程参数。

    Returns:
        全部结束为 0，中止为 1，用户取消为 130。
    """
    args = _options(argv)
    tasks = () if args.return_agv else ((args.only,) if args.only else tuple(TASKS))
    log_dir = ROOT / "logs" / f"rua_{datetime.now():%Y%m%d_%H%M%S_%f}"
    log_dir.mkdir(parents=True, exist_ok=False)
    path = log_dir / "run.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(path, "x", "utf-8")])
    try:
        with ExitStack() as stack:
            b, cfg, views = _setup(args, stack)
            LOG.info("本次 %s，关节速度 %.1f%%，日志 %s", " → ".join(tasks) or "仅回 AGV 观察位", args.speed, path)
            if not args.return_agv:
                LOG.info("轨迹 %s，空中过渡 %.1f 秒，观察与抓放 %.1f 秒，预热 %d 帧",
                         "19:50 原路线" if args.legacy_path else "精简路线",
                         SETTLE_S if args.legacy_path else AIR_SETTLE_S, SETTLE_S, args.warmup_frames)
                if "p1" in tasks and not args.preview_only:
                    LOG.info("P1 放置后%s托盘归中", "执行" if args.legacy_path else "跳过")
            for task in tasks:
                LOG.info("%s %s", task, TASKS[task])
            LOG.info("实时视觉工具偏置 %s mm，飞机基座微调 %s mm，托盘基座微调 %s mm",
                     {k:args.offsets[k] for k in tasks}, (args.dx, args.dy, args.dz), args.p2_dxyz)
            LOG.info("放置偏置 %s mm，P2 关节过渡、P3 竖直段预检失败时不开始转运", args.place_offsets)
            LOG.info("若首观察位最大单轴差超过 45°，先经 initial_pose。请确认两段扫掠范围及腕线净空。")
            LOG.info("确认空手张开、全程净空、工件定位、各站静止且无人。")
            if args.return_agv:
                LOG.info("仅空手回 AGV 观察位。传送带 pos1 至初始位 J1 转动约 146.5°，无手部、相机或推理。")
            elif args.preview_only:
                LOG.info("观察预览：若不在观察位会先移动至观察位。无手部连接、下探或抓放。")
            else:
                if "p2" in tasks:
                    LOG.info("中途自动抓放，不回初始位。P2 提起后疑似空夹须人工确认，其他段仅告警。")
                else:
                    LOG.info("中途自动抓放，不回初始位。提起后疑似空夹仅告警，不能证明夹稳。")
                LOG.info("P2 Hall=%d，微调 %s mm，抓前停顿=%s。飞机 Hall=250。",
                         args.tray_hall,args.p2_dxyz,args.pause_at_p2_grasp)
                if "p2" in tasks and args.tray_hall < 235:
                    LOG.warning("托盘目标低于 235，此时固定空夹阈值可能漏检。")
                LOG.info("硬件严重错误立即停机，单独 MOT_BLOCK 记录原帧，异常不自动松手。")
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
            if input("就绪，请手握急停并按 Enter 开始执行（Ctrl+C 取消）") != "":
                LOG.info("已取消，未连接设备")
                return 130
            s = _Station(b, cfg, log_dir)
            # 主线程可响应 Ctrl+C，即使控制器的阻塞 MoveJ 尚未返回。
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    job = pool.submit(_execute, s, tasks, views, args)
                    while not job.done():
                        wait([job], timeout=0.05)
                    job.result()
                    s.check()
                except (Exception, KeyboardInterrupt) as exc:
                    s.stop(type(exc).__name__)
                    raise
            LOG.info("所选程序段全部结束")
            return 0
    except KeyboardInterrupt:
        LOG.warning("前台取消")
        return 130
    except Exception as exc:
        LOG.error("退出。%s %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
