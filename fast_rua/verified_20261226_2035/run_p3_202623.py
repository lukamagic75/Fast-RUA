"""一次前台 P3 验证。只接受 20261226_202623 已确认的独立六轴放置示教点。"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import hashlib
import importlib.util
import json
import logging
import sys
import time

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "run_rua_p1_p4.py"
CORE_SHA = "9394b38ef2d460066a3ceb8ee9191311655af636d9f31a759f61fd5ee3553f94"
POSE = ROOT / "poses/20261226_202623_2f47c3a1.json"
POSE_SHA = "e591defa1e5e65927195b5d4e49a8cc750364a4dd4be93fdd5015ec919d718d6"
PICK = "HMIRobotCatchAUVFromCurving"
PLACE = "HMIRobotPutDownAUVIntoAssembly"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def pinned(path, expected):
    require(path.resolve(strict=True) == path and path.is_file()
            and not path.is_symlink() and path.stat().st_nlink == 1, f"非独立文件 {path.name}")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"文件摘要不符 {path.name}")
    return data


def load_runner():
    # Only load the verified original. No global patching and no cached bytecode.
    data = pinned(CORE, CORE_SHA)
    spec = importlib.util.spec_from_file_location("_p3_original_202623", CORE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(data, str(CORE), "exec"), module.__dict__)
    return module


r = load_runner()


def options():
    return r._options(["--only", "p3", "--legacy-path", "--speed", "15",
                       "--place-offset-p3=0,0,0"])


def independent_config(b, original, args):
    """Use one new nominal pos2 in a private copy. Do not add the former placement trim."""
    require(args.only == "p3" and args.legacy_path and args.speed == 15.0
            and args.warmup_frames == 30 and not args.preview_only and not args.return_agv
            and args.place_offsets["p3"] == (0., 0., 0.), "P3 单站参数不符")
    require((b.ACTION_SEQUENCE[4], b.ACTION_SEQUENCE[5]) == (PICK, PLACE), "站点名称不符")
    point = json.loads(pinned(POSE, POSE_SHA))
    require(point["schema"] == "T005_POSE_V1" and point["stationary_ok"] is True
            and point["motion_write_count"] == 0 and point["host"] == original["robot_ip"]
            and point["units"] == ["deg", "mm,deg"] and point["window_ns"] >= 500_000_000
            and point["receive_batches"] >= 25 and point["flags"]["tool"] == original["tool"] == 0
            and point["flags"]["user"] == original["user"] == 0, "示教记录与工位不匹配")
    q = b.vector(point["jt_cur_pos"], 6, "新示教六轴")
    tcp = b.vector(point["tl_cur_pos"], 6, "新示教工具位姿")
    b.check_joints(q, original["limits"])
    cfg = deepcopy(original)
    cfg["operation"][PLACE]["pos2"] = q.copy()
    b.validate_config(cfg)
    motion = cfg["motion"]
    require(motion["joint_speed_percent"] == motion["linear_speed_percent"] == 15.
            and motion["settle_s"] == .5 and cfg["limits"] == original["limits"], "速度或限制不符")
    return cfg, r._Point(q, tcp)


class UnloadAtTeach:
    """One explicit foreground release at the taught point, followed by B's normal open check."""
    def __init__(self, station, native):
        self.station = station
        self.native = native

    def __getattr__(self, key):
        return getattr(self.native, key)

    def init_hand(self, hand):
        s = self.station
        require(hand is s.hand and self.native.wait_hand_ready(hand), "未收到新鲜三指反馈")
        plan = s.check_plan()
        s._verify_endpoint(plan.lower)
        positions = [x[0] for x in s.trace.current()]
        r.LOG.info("卸载前 Hall %s，仅允许在本次新示教点卸载", positions)
        if not all(abs(x) <= r.OPEN_HALL for x in positions):
            require(len(positions) == 3 and all(x >= 80 for x in positions), "手势异常，不松爪")
            s.gate_at(plan.lower, "确认无人机已由工装完全承托、不会掉落或勾挂，人员撤出、回撤路径净空。"
                      "按 Enter 在原位同步张开三指并竖直上退到 pos3，其他键取消。")
            require(all(x[0] >= 80 for x in s.trace.current()), "确认时手势改变，不松爪")
            s.audit_label = "P3_START.unload"
            s.fingers("release")
            s._verify_endpoint(plan.lower)
        else:
            s.gate_at(plan.lower, "已全开，不松爪。确认人员撤出、回撤路径净空后按 Enter 竖直上退到 pos3。")
        s.open_idle()
        self.native.init_hand(hand)
        s.check()
        s._verify_endpoint(plan.lower)


class SingleP3(r._Station):
    def __init__(self, b, cfg, folder, taught):
        super().__init__(b, cfg, folder)
        self.taught = taught
        self.legacy_path = True
        self.unload_first = False

    def matches(self, state, point):
        return (self.vision.dp.delta(state["joint"], point.q) <= .5
                and self.vision.close(state["tcp"], point.tcp, 1., 1.))

    def check_plan(self):
        require(self.run_tasks == ("p3",) and set(self.placements) == {"p3"}, "只允许 P3")
        plan = self.placements["p3"]
        require(isinstance(plan, r._Placement)
                and self.vision.dp.delta(plan.lower.q, self.taught.q) <= .05
                and self.vision.close(plan.lower.tcp, self.taught.tcp, .1, .1),
                "新基准正逆解与示教记录不一致")
        require(plan.above.tcp[:2] == plan.lower.tcp[:2]
                and plan.above.tcp[3:] == plan.lower.tcp[3:]
                and abs(plan.above.tcp[2] - plan.lower.tcp[2] - 35.) < 1e-6,
                "仅验收新基准正上方 35 mm 的垂直段")
        return plan

    def open_idle(self):
        self.check()
        state = self.arm.require_idle()
        values = self.trace.current()
        require(len(values) == 3 and all(abs(row[0]) <= r.OPEN_HALL for row in values),
                "三指未全开，停止且不自动松爪")
        return state

    def connect(self, stack, *, preview=False):
        require(not preview, "单站入口不接受预览")
        plan = self.check_plan()
        if self.unload_first:
            native = self.b
            self.b = UnloadAtTeach(self, native)
            try:
                super().connect(stack, preview=False)
            finally:
                self.b = native
            self._verify_endpoint(plan.lower)
        else:
            super().connect(stack, preview=False)
        self.prepare_start(plan)
        if self.unload_first:
            out = self.cfg["operation"][PLACE]["pos3"]
            self.gate_at(r._Point(out, self.fk(out)),
                         "已在装配位 pos3 停稳。按现场隔离流程将无人机放正到雕刻机。"
                         "确认装配位空、人员撤出、扫掠区和腕线净空后按 Enter 开始 P3 实抓。")
            self.open_idle()

    def prepare_start(self, plan):
        # Never sweep from the low teaching position. Require an identified start.
        state = self.open_idle()
        out = self.cfg["operation"][PLACE]["pos3"]
        if self.matches(state, plan.lower):
            r.LOG.info("已核对空手位于示教低点，先沿基座 Z 垂直退出 35 mm")
            super().vertical("P3_START.pos2_above", plan.lower, plan.above)
            state = self.open_idle()
            require(self.matches(state, plan.above), "起步抬升点不符")
        if self.matches(state, plan.above):
            self._verify_endpoint(plan.above)
            self.open_idle()
            self.move("P3_START.pos3", out)
            state = self.open_idle()
            require(self.matches(state, r._Point(out, self.fk(out))), "起步撤离点不符")
        for name, q in (("装配位 pos3", out), ("initial_pose", self.cfg["initial_pose"]),
                        ("P3 观察位", self.cfg["observation"][PICK])):
            if self.vision.dp.delta(state["joint"], q) <= .5:
                point = r._Point(q, self.fk(q))
                self._verify_endpoint(point)
                self.open_idle()
                r.LOG.info("起步点已核对 %s，进入原路线", name)
                return
        raise RuntimeError("不在新示教点、其上方 35 mm、原装配 pos3、初始位或 P3 观察位，禁止起步")

    def confirm_descent(self, start):
        self.gate_at(start, "已停在新点正上方 35 mm。防护区外核对持件、立柱与夹板净空。"
                     "确认后按 Enter 垂直下放，其他键中止并保持抓持。")

    def gate_at(self, start, prompt):
        import msvcrt
        self._verify_endpoint(start)
        while msvcrt.kbhit():
            msvcrt.getwch()
        r.LOG.info("%s", prompt)
        while not msvcrt.kbhit():
            self.check()
            self.trace.current()
            time.sleep(.025)
        require(msvcrt.getwch() == "\r", "操作员取消，保持当前手部状态")
        self.check()
        self.trace.current()
        self._verify_endpoint(start)

    def vertical(self, label, start, end):
        plan = self.placements["p3"]
        if label == PLACE + ".pos2_place":
            require((start, end) == (plan.above, plan.lower), "下放目标不符")
            self.confirm_descent(start)
        else:
            require(label == PLACE + ".pos2_above" and (start, end) == (plan.lower, plan.above),
                    "抬升目标不符")
        super().vertical(label, start, end)


def main(argv):
    unload = argv == ["--unload-first", "--execute"]
    if not unload and argv != ["--execute"]:
        print("仅 --execute 启动一次前台 P3，原路线 15%。未连接。")
        return 2
    import msvcrt
    args = options()
    with ExitStack() as stack:
        b, original, views = r._setup(args, stack)
        cfg, taught = independent_config(b, original, args)
        folder = ROOT / "logs" / f"rua_{datetime.now():%Y%m%d_%H%M%S_%f}"
        folder.mkdir(exist_ok=False)
        log = folder / "run.log"
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(log, "x", "utf-8")])
        r.LOG.info("本次 p3，关节速度 15.0%%，日志 %s", log)
        r.LOG.info("轨迹 19:50 原路线，空中过渡 0.5 秒，观察与抓放 0.5 秒，预热 30 帧")
        r.LOG.info("独立六轴基准 %s SHA256=%s，原脚本 SHA256=%s", POSE.name, POSE_SHA, CORE_SHA)
        r.LOG.info("放置 pos2 关节 %s，TCP %s，放置偏置 (0,0,0) mm，飞机 Hall=250", *taught)
        if unload:
            r.LOG.info("先核对新点与三指状态，等现场确认后才可同步张手并退至 pos3。装料完成还需再次确认。")
        else:
            r.LOG.info("确认空手全开、无人机在雕刻机、装配位空、无人进入、两段扫掠及腕线净空。")
        r.LOG.info("若从新示教低点起步，先垂直上升 35 mm 退到 pos3，再经初始位去观察。"
                   "持件到新点上方另等 Enter。异常不自动松爪。")
        while msvcrt.kbhit():
            msvcrt.getwch()
        if not unload and input("手握急停，确认后按 Enter 开始单次 P3（Ctrl+C 取消）") != "":
            r.LOG.info("取消，未连接设备")
            return 130
        station = SingleP3(b, cfg, folder, taught)
        station.unload_first = unload
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                job = pool.submit(r._execute, station, ("p3",), views, args)
                while not job.done():
                    wait([job], timeout=.05)
                job.result()
                station.check()
            except (Exception, KeyboardInterrupt) as exc:
                station.stop(type(exc).__name__)
                raise
        r.LOG.info("所选程序段全部结束")
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        logging.warning("前台取消")
        raise SystemExit(130)
    except Exception as exc:
        logging.error("退出。%s %s", type(exc).__name__, exc)
        raise SystemExit(1)
