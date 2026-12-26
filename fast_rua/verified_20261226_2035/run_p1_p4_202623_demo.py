"""P1–P4 工位验证，固定原路线 15%，仅 P3 放置使用 20:26:23 单站验收点。"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import hashlib
import importlib.util
import logging
import sys

ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / "run_p3_202623.py"
PIN = "5501fa80bb4949ef6c2cfcc57efef5378a0154f057128b12474c46ff55e8ed29"
TASKS = ("p1", "p2", "p3", "p4")


def reference():
    data = ENTRY.read_bytes()
    if (ENTRY.resolve() != ENTRY or ENTRY.is_symlink() or ENTRY.stat().st_nlink != 1
            or hashlib.sha256(data).hexdigest() != PIN):
        raise RuntimeError("已验收的 P3 单站入口摘要或路径不符")
    spec = importlib.util.spec_from_file_location("_validated_p3_202623", ENTRY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(data, str(ENTRY), "exec"), mod.__dict__)
    return mod


p = reference()
r, require = p.r, p.require


def options():
    args = r._options(["--legacy-path", "--speed", "15", "--tray-hall", "275",
                       "--place-offset-p3=0,0,0"])
    require(tuple(r.TASKS) == TASKS and args.only is None and args.legacy_path
            and args.speed == 15. and args.tray_hall == 275 and args.warmup_frames == 30
            and args.place_offsets["p3"] == (0., 0., 0.) and not args.return_agv
            and not args.preview_only, "四段参数不符")
    return args


class FullRoute(r._Station):
    def __init__(self, b, original, folder, views):
        super().__init__(b, original, folder)
        self.original = original
        self.views = views
        # _execute computes both fixed plans before connect. Only its planning
        # config has the taught pos2. The robot and all visual grasps use original.
        self.cfg, self.taught = p.independent_config(b, original, p.options())
        self.legacy_path = True

    def accept_plans(self):
        require(self.run_tasks == TASKS and set(self.placements) == {"p2", "p3"}
                and isinstance(self.placements["p2"], r._TrayPlacement)
                and isinstance(self.placements["p3"], r._Placement), "缺少四段预检")
        plan = self.placements["p3"]
        require(self.vision.dp.delta(plan.lower.q, self.taught.q) <= .05
                and self.vision.close(plan.lower.tcp, self.taught.tcp, .1, .1)
                and plan.above.tcp[:2] == plan.lower.tcp[:2]
                and plan.above.tcp[3:] == plan.lower.tcp[3:]
                and abs(plan.above.tcp[2]-plan.lower.tcp[2]-35.) < 1e-6,
                "P3 新示教点或竖直段与单站不符")
        # _pair uses the original Assembly.pos2 as P4's visual grasp reference.
        # The accepted P3 lower/above pair is already frozen in self.placements.
        self.cfg = self.original
        require(self.arm.config is self.original and
                self.cfg["operation"][p.PLACE]["pos2"] != self.taught.q, "P4 抓取参考位异常")
        r.LOG.info("P3 独立落点 %s，P4 原抓取参考关节 %s",
                   plan.lower.tcp, self.cfg["operation"][p.PLACE]["pos2"])

    def connect(self, stack, *, preview=False):
        require(not preview, "仅四段实抓")
        self.accept_plans()
        super().connect(stack, preview=False)
        state = self.arm.require_idle()
        keys = self.b.ACTION_SEQUENCE
        choices = (("装配位 pos3", self.cfg["operation"][p.PLACE]["pos3"]),
                   ("initial_pose", self.cfg["initial_pose"]),
                   ("P1 观察位", self.views[keys[0]]),
                   ("传送带 pos1", self.cfg["operation"][keys[7]]["pos1"]))
        for name, q in choices:
            if self.vision.dp.delta(state["joint"], q) <= .5:
                self._verify_endpoint(r._Point(q, self.fk(q)))
                hand = self.trace.current()
                require(len(hand) == 3 and all(abs(x[0]) <= r.OPEN_HALL for x in hand),
                        "手部未全开，保持原状")
                r.LOG.info("起步点已核对 %s，按原路线进入 P1", name)
                return
        raise RuntimeError("不在已核对起步点，未发运动指令")

    def vertical(self, label, start, end):
        require(self.current_task == "p3" and self.cfg is self.original, "非法竖直段")
        plan = self.placements["p3"]
        if label == p.PLACE + ".pos2_place":
            require((start, end) == (plan.above, plan.lower), "非已核对下放路径")
            self._verify_endpoint(start)
            self.check()
            self.trace.current()
            self._verify_endpoint(start)
            r.LOG.info("P3 上方 35 mm 停稳与手部反馈复核完成，自动垂直下放。")
        else:
            require(label == p.PLACE + ".pos2_above" and (start, end) == (plan.lower, plan.above),
                    "非已核对撤离路径")
        super().vertical(label, start, end)


def main(argv):
    if argv != ["--execute"]:
        print("仅 --execute 启动一次前台 P1 → P4 15%。未连接。")
        return 2
    import msvcrt
    args = options()
    with ExitStack() as stack:
        b, cfg, views = r._setup(args, stack)
        folder = ROOT / "logs" / f"rua_{datetime.now():%Y%m%d_%H%M%S_%f}"
        folder.mkdir(exist_ok=False)
        log = folder / "run.log"
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(log, "x", "utf-8")])
        station = FullRoute(b, cfg, folder, views)
        r.LOG.info("本次 p1 → p2 → p3 → p4，关节速度 15.0%%，日志 %s", log)
        r.LOG.info("轨迹 19:50 原路线，空中过渡 0.5 秒，观察与抓放 0.5 秒，预热 30 帧")
        r.LOG.info("P1 后执行托盘归中。P2 Hall=275，疑似空夹需人工复核。飞机 Hall=250。")
        r.LOG.info("P3 六轴基准 %s SHA256=%s，附加放置偏置 0,0,0，TCP %s",
                   p.POSE.name, p.POSE_SHA, station.taught.tcp)
        r.LOG.info("原脚本 SHA256=%s，单站 SHA256=%s。录屏版 P3 上方 35 mm 复核通过后自动下放。", p.CORE_SHA, PIN)
        r.LOG.info("确认 AGV 托盘和无人机放正，雕刻机、装配位、传送带空，手全开。"
                   "人员撤出，经初始位至观察位的扫掠区和腕线净空。异常不自动松爪。")
        while msvcrt.kbhit():
            msvcrt.getwch()
        if input("手握急停，确认全程净空后按 Enter 开始 P1 → P4（P3 自动下放，Ctrl+C 取消）") != "":
            r.LOG.info("取消，未连接设备")
            return 130
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                job = pool.submit(r._execute, station, TASKS, views, args)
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
