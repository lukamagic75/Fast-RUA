"""P1-only motion and checkpoint adapter. Importing this file opens no device."""
import os
import signal
import threading
import time
from pathlib import Path
import msvcrt

import arm_io as a
import dump_pose as dp
import hand_io as h
from dump_pose import require as check

RUN_ID = "20261220_165017_572cacfa"
PICK = "HMIRobotCatchAUVFromAGV"
PLACE = "HMIRobotPutDownAUVIntoCurving"
BACK = "ChildCMDRobotRecenterTray"
SPEED = 10
SETTLE = .5
IDLE_TIMEOUT = 10.
Q_MAX = .15


def received(row):
    return row["metadata"]["receive_time"]["value"]


def still_packet(packet):
    return (all(packet[key] == val for key, val in dp.IDLE.items())
            and max(map(abs, dp.vec(packet["actual_qd"]))) <= Q_MAX)


def at_target(packet, target):
    return (dp.delta(dp.vec(packet["jt_cur_pos"]), dp.vec(target["jt_cur_pos"])) <= .5
            and a.close(packet["tl_cur_pos"], target["tl_cur_pos"], 1., 1.))


def checked_packet(row):
    # Do not classify a single speed sample as a controller fault.
    packet = row["packet"]
    check(packet["robot_state"] != 4, "控制器已进入拖动状态")
    dp.check(row, live=False, idle=False)
    for name in ("robot_mode", "rbtEnableState"):
        check(type(packet[name]) is int and packet[name] == 1, "控制模式或使能变化 " + name)
    for name in ("frame_cnt", "program_state", "mc_queue_len"):
        check(type(packet[name]) is int, "状态字段类型错误 " + name)
    # The pinned 954 layout decodes frame_cnt as c_byte (struct 'b'), including negative values.
    check(-128 <= packet["frame_cnt"] <= 127, "帧号非法")
    check(packet["program_state"] in (1, 2) and packet["mc_queue_len"] in (0, 1),
          "非预期的程序状态或运动队列")
    return packet


class SettlingArm(a.Arm):
    """Only the P1 entry uses this class. Existing T005 entry points are unchanged."""

    def __init__(self, space, log):
        check(space.speed == SPEED, "P1 只允许 10%")
        super().__init__(space, log)
        self.hand_touched = False
        self.fault_sample = None
        self.quiet_pair = []

    def _observe(self, row):
        p = checked_packet(row)
        self.space.q(p["jt_cur_pos"])
        self.space.tcp(p["tl_cur_pos"])
        with self.lock:
            prev = self.last
            if prev is not None:
                check(row["connection_id"] == prev["connection_id"] and
                      received(row) >= received(prev), "状态连接变化或接收时间倒退")
            if self.path is not None:
                a.guard_path(self.path, p)
            if self.anchor is not None:
                check(at_target(p, self.anchor), "停留期间位姿偏移")
                check(p["mc_queue_len"] == 0 and p["program_state"] == 1, "出现非本程序的运动任务")
            # A repeated frame cannot advance either the watchdog or the idle count.
            if not still_packet(p):
                self.quiet_pair.clear()
            if prev is not None and p["frame_cnt"] == prev["packet"]["frame_cnt"]:
                return
            if still_packet(p):
                self.quiet_pair = (self.quiet_pair + [row])[-2:]
            self.last = row

    def pump(self):
        # Preserve observation after an interlock fires so StopMotion has fresh evidence.
        try:
            while not self.quit.is_set():
                check(not self.rx.error, "反馈接收中断")
                batch = self.rx.drain_packets()
                self.rx.drain_chunks()
                if not batch:
                    time.sleep(.003)
                    continue
                for row in batch:
                    with self.lock:
                        self.history = (self.history + [row])[-128:]
                    if self.failure is not None or self.stopped:
                        continue
                    try:
                        self._observe(row)
                    except Exception as ex:
                        p = row["packet"]
                        self.fault_sample = dict(frame=p.get("frame_cnt"), qd=p.get("actual_qd"),
                                                 received_ns=received(row), fault=str(ex))
                        self.failure = ex
        except BaseException as ex:
            self.failure = ex

    def latest(self):
        check(not self.stopped, "本会话已停止")
        if self.failure is not None:
            raise self.failure
        row = self.last
        check(row is not None and not self.rx.error, "无有效反馈或反馈断开")
        checked_packet(row)  # Includes the independent 200 ms host-age limit.
        return row

    def require_idle(self, expected=None, cancel=None, on_ready=None):
        barrier = time.monotonic_ns()
        until = time.monotonic() + IDLE_TIMEOUT
        while time.monotonic() < until:
            check(cancel is None or not cancel.is_set(), "动作已取消")
            if self.last is None and self.failure is None:
                time.sleep(.004)
                continue
            self.latest()
            self.guard()
            with self.lock:
                rows = self.quiet_pair[:]
                if (len(rows) == 2 and rows[-1] is self.last and received(rows[0]) > barrier
                        and rows[0]["packet"]["frame_cnt"] != rows[1]["packet"]["frame_cnt"]
                        and all(still_packet(checked_packet(r)) for r in rows)
                        and (expected is None or all(at_target(r["packet"], expected) for r in rows))):
                    check(self.failure is None and not self.stopped, "联锁触发")
                    if on_ready is not None:
                        on_ready(rows[-1]["packet"])
                    return rows[-1]["packet"]
            time.sleep(.004)
        raise TimeoutError("10 秒内未取得连续两帧静止且到位的反馈")

    still = require_idle

    def dwell(self, seconds):
        end = time.monotonic() + seconds
        while True:
            self.latest()
            self.guard()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(.01, remaining))

    def wait_target(self, dispatch, item, deadline):
        target = item["end"]
        while time.monotonic() < deadline:
            row = self.latest()
            self.guard()
            if dispatch.done.is_set():
                if dispatch.error is not None:
                    raise dispatch.error
                p = row["packet"]
                if (received(row) > dispatch.ack and p["motion_done"] == 1 and
                        dp.delta(p["jt_cur_pos"], target["jt_cur_pos"]) <= .5):
                    self.log("target_reached", name=item["name"], qd=p["actual_qd"],
                             frame=p["frame_cnt"], receive=received(row))
                    self.dwell(SETTLE)
                    final = self.require_idle(target)
                    self.guard()
                    with self.lock:
                        self.current = self.anchor = final
                        self.path = self.active = None
                    self.log("arrived", name=item["name"], ack=dispatch.ack,
                             q=final["jt_cur_pos"], tcp=final["tl_cur_pos"],
                             frame=final["frame_cnt"], qd=final["actual_qd"])
                    print(item["name"], "已停稳", flush=True)
                    return
            time.sleep(.004)
        raise TimeoutError("MoveJ 应答或到位超时，禁止自动重试")

    def run_leg(self, item):
        check(self.allowed and not self.stopped and self.active is None, "动作未授权或上一段未结束")
        check(item["kind"] == "MoveJ" and self.space.speed == SPEED, "仅允许 10% MoveJ")
        check(at_target(self.current, item["start"]), "起点不一致")
        self.require_idle(self.current)
        self.guard()
        end = item["end"]
        args = a.rpc_args("MoveJ", self.space.q(end["jt_cur_pos"]),
                          self.space.tcp(end["tl_cur_pos"]), SPEED)
        d = a.Dispatch()
        self.active = d

        def mark_in_flight(packet):
            # Called under the arm lock with two new stationary readings.
            check(not d.cancel.is_set() and self.allowed, "发送前取消")
            check(at_target(packet, item["start"]), "发送前起点变化")
            a.guard_path(item, packet)
            self.path, self.anchor, self.sent = item, None, True

        def validate():
            self.require_idle(self.current, d.cancel, mark_in_flight)

        def worker():
            try:
                a.request(self.io, "MoveJ", args, d, validate)
                d.ack = time.monotonic_ns()
            except BaseException as ex:
                d.error = ex
            finally:
                d.done.set()

        self.log("intent", name=item["name"], method="MoveJ", arguments=args)
        thread = threading.Thread(target=worker, daemon=True)
        self.threads.append(thread)
        thread.start()
        self.wait_target(d, item, time.monotonic() + 90.)

    def _after_stop(self, barrier):
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            with self.lock:
                rows = self.history[-3:]
            try:
                if (len(rows) == 3 and received(rows[0]) > barrier and
                    all(still_packet(checked_packet(r)) for r in rows) and
                    all(b["packet"]["frame_cnt"] != x["packet"]["frame_cnt"] and
                        received(b) > received(x) and b["connection_id"] == x["connection_id"]
                        for x, b in zip(rows, rows[1:])) and
                    all(dp.delta(r["packet"]["jt_cur_pos"], rows[-1]["packet"]["jt_cur_pos"]) <= .05
                        for r in rows) and time.monotonic_ns() - barrier >= 500_000_000):
                    return True
            except (KeyError, ValueError, TypeError):
                pass
            time.sleep(.01)
        return False

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        self.allowed = False
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            dispatch = self.active
            if dispatch:
                dispatch.seal()
            if not (self.sent or self.hand_touched):
                return
            print("中断，正在请求停臂。禁止继续操作或自动松手，请在防护区外核实。", flush=True)
            rpc = self.io["RPC"](dp.HOST, [], write=True, timeout=1.)
            results = {}
            for method in ("StopMotion", "ImmStopJOG"):
                try:
                    result = rpc.call(method)
                    results[method] = type(result) is int and result == 0
                except Exception as ex:
                    results[method] = str(ex)
            barrier = time.monotonic_ns()
            observed = self._after_stop(barrier)
            uncertain = bool(dispatch and dispatch.started and
                             (not dispatch.ack or not dispatch.done.is_set() or dispatch.error))
            ok = (results["StopMotion"] is True and observed and not uncertain and not self.rx.error)
            self.log("stop", rpc=results, post_stop_idle=observed, unresolved=uncertain,
                     barrier_ns=barrier, fault=self.fault_sample, observed_stopped=ok)
            print("已观察到新静止反馈。" if ok else "停止未核实，请现场安全处置。", flush=True)
        finally:
            signal.signal(signal.SIGINT, previous)

    def __exit__(self, typ, exc, tb):
        try:
            if typ and (self.active or self.sent or self.hand_touched):
                self.stop()
        finally:
            self.close()

def _permission(arm, token, prompt):
    """Require a new, exact console word, while continuing to watch the station."""
    a.front()
    arm.require_idle(arm.current)
    arm.guard()
    quiet = time.monotonic()
    while time.monotonic() - quiet < .45:
        arm.latest()
        arm.guard()
        if msvcrt.kbhit():
            msvcrt.getwch()
            quiet = time.monotonic()
        time.sleep(.01)
    print(f"\n{prompt}\n请留在防护区外。确认后输入 {token} 并回车，Ctrl+C 中止。", flush=True)
    check(not msvcrt.kbhit(), "检测到提前输入，本次取消")
    arm.log("waiting", action=token)
    value = ""
    while True:
        arm.latest()
        arm.guard()
        if not msvcrt.kbhit():
            time.sleep(.01)
            continue
        key = msvcrt.getwch()
        if key == "\r":
            print(flush=True)
            break
        if key == "\b" and value:
            value = value[:-1]
            print("\b \b", end="", flush=True)
            continue
        check(key in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" and len(value) < len(token), "确认已取消")
        value += key
        print(key, end="", flush=True)
    check(value == token and not msvcrt.kbhit(), "确认词不符或输入重复")
    arm.require_idle(arm.current)
    arm.guard()
    arm.log("operator", action=token)
    return token


def hand_open(hall):
    # This hand reads -3, -3, -2 at rest with the commanded open target of zero.
    return len(hall) == 3 and all(type(x) is int and abs(x) <= 5 for x in hall)


def _hand_target(arm, hand, permission, target, dwell):
    check(arm.allowed and not arm.stopped and arm.active is None and arm.anchor is not None,
          "未授权，或尚未停稳")
    check((permission, hand.holding, target) in (("DESCEND", False, 0),
          ("CLOSE", False, 250), ("PLACE", True, 0)), "手部阶段错误")
    check(not hand.failed and hand.dev.get_grip_hall_value() == 250, "手部目标改变")
    arm.require_idle(arm.current)
    before = hand.check()
    arm.log("hand_intent", permission=permission, hall_target=target, before=before)
    arm.guard = hand.snapshot
    try:
        for finger in h.IDS:
            arm.require_idle(arm.current)
            hand.snapshot()
            arm.latest()
            arm.log("finger_attempt", permission=permission, finger=finger, target=target)
            arm.hand_touched = True
            check(hand.dev._send_control_frame_hall(finger, target, 200) is True,
                  "单指提交失败，禁止自动重发")
            if finger != h.IDS[-1]:
                arm.dwell(.05)
        sent = time.monotonic_ns()
        arm.dwell(dwell)
        limit = time.monotonic() + 3.
        prior, consecutive, samples = before, 0, 0
        while time.monotonic() < limit:
            arm.latest()
            rows = hand.snapshot()
            if h.after_all(rows, prior, sent):
                prior = rows
                hall = [r[2] for r in rows]
                accepted = h.classify(hall, True) if target == 250 else hand_open(hall)
                samples += 1
                if samples == 1:
                    arm.log("hand_first_feedback", action=permission, hall=hall)
                consecutive = consecutive + 1 if accepted else 0
                if consecutive >= 3:
                    hand.holding = target == 250
                    arm.guard = hand.check
                    arm.require_idle(arm.current)
                    hand.check()
                    arm.log("hand_verified", action=permission, hall=hall, submitted_ns=sent)
                    return
            time.sleep(.005)
        arm.log("hand_timeout", action=permission, samples=samples, last=[r[2] for r in prior])
        raise TimeoutError("三指新反馈不全或未达到指定开合状态")
    except BaseException:
        hand.failed = True
        raise


def check_fresh_plan(legs):
    """The original pick pos1 can coincide with the visual pre-grasp."""
    names = [leg["name"] for leg in legs]
    check(names[:3] == ["预抓", "接近", "返回预抓"] and names[3:-5] in ([], ["AGV.pos1"])
          and names[-5:] == [PLACE + ".pos1", PLACE + ".pos2", PLACE + ".pos1",
                             BACK + ".pos1", BACK + ".pos2"]
          and all(leg["kind"] == "MoveJ" and leg["travel"] for leg in legs),
          "P1 分段或放置顺序不符")


def finish_fresh(arm, hand, legs, fresh, confirm):
    """New camera batch only. The operator has already approved only the first leg."""
    arm.require_idle(legs[0]["end"])
    print("预抓已停稳，三指 Hall", [r[2] for r in hand.check()], flush=True)
    fresh()
    cmd = confirm("DESCEND", "【2/4 接近】确认空手、飞机和工装未动、接近路径净空。三指张至 0 后关节接近，到位停住，不合爪。")
    fresh()
    if not hand_open([r[2] for r in hand.check()]):
        _hand_target(arm, hand, cmd, 0, .8)
    def opened():
        check(hand_open([r[2] for r in hand.check()]), "三指未在张开窗口或开度变化")
    arm.guard = opened
    opened()
    fresh()
    arm.run_leg(legs[1])
    arm.require_idle(legs[1]["end"])
    cmd = confirm("CLOSE", "【3/4 夹取】从防护区外确认三指对准、回撤净空。合爪 250，退回预抓位和 AGV.pos1 后停住。")
    opened()
    _hand_target(arm, hand, cmd, 250, 1.)
    for leg in legs[2:-5]:
        arm.run_leg(leg)
    arm.require_idle(legs[-6]["end"])
    print("AGV 预抓位已停稳，三指 Hall", [r[2] for r in hand.check()], flush=True)
    cmd = confirm("PLACE", "【4/4 放置】确认夹持可靠、雕刻机承托就绪、搬运和撤离路径净空。到放置点停稳后张手，退回并撤至 RECENTER.pos2。")
    for leg in legs[-5:-3]:
        arm.run_leg(leg)
    check(at_target(arm.require_idle(arm.current), legs[-4]["end"]), "未到放置点，禁止松爪")
    _hand_target(arm, hand, cmd, 0, .8)
    arm.guard = opened
    for leg in legs[-3:]:
        arm.run_leg(leg)
    arm.require_idle(legs[-1]["end"])
    opened()
    arm.log("p1_complete", q=arm.current["jt_cur_pos"])
    print("P1 完成，已在 RECENTER.pos2 停稳。", flush=True)


def _load_checkpoint(source):
    root = dp.ROOT / "quick_runs" / RUN_ID
    check(Path(source).resolve(strict=True) == root == root.resolve(strict=True),
          "仅支持指定的 16:51 预抓批次")
    raw = dp.local_file(root / "events.jsonl",
                        "948759b2dc5155d4b2123a09d2c768cbff3720e55893725979c69f279ae24af8")
    events = [dp.strict_json(line) for line in raw.splitlines() if line.strip()]
    data = dp.strict_json(dp.local_file(root / "reference.json",
                        "d19003ac8cee96614bfacbb465616896b164c255e2ffbef395054e570fa5e7aa"))
    capture = dp.strict_json(dp.local_file(root / "capture.json",
                        "97d418ac6738a00048a675ab7cd5dfcd3be71bd48cc0134090ab2fbfd213df0a"))
    initial = [r for r in events if r["event"] == "initial"][-1]
    plans = [r for r in events if r["event"] == "plan"]
    arrived = [r for r in events if r["event"] == "arrived"]
    check(len(plans) == 9 and len(arrived) == 1 and arrived[0]["name"] == "预抓"
          and [e["name"] for e in events if e["event"] == "intent"] == ["预抓"]
          and all(e["event"] != "finger_attempt" for e in events), "批次不在预抓阶段")
    check(data["grasp_ok"] is True and len(data["ik"]) == 2 and
          all(r["code"] == 0 and r["valid"] is True for r in data["ik"]), "批次逆解未通过")
    check(dp.delta(data["ik_hover"], arrived[0]["q"]) <= .5 and
          dp.delta(data["ik_hover"], plans[0]["end"]["jt_cur_pos"]) < .001 and
          dp.delta(data["ik_grasp"], plans[1]["end"]["jt_cur_pos"]) < .001, "运动记录与目标不一致")
    q, tcp, pin = a.read_pose("20261220_152243_26ad2345.json")
    check(pin == "f8a5513765d952b8165560fe6972213dfb5b578abe4f3cf41529eb64cea7a4b1"
          and dp.delta(initial["q"], q) < .05 and a.close(initial["tcp"], tcp)
          and dp.delta(initial["q"], capture["before"]["jt_cur_pos"]) < .05
          and a.close(initial["tcp"], capture["before"]["tl_cur_pos"]), "观察位来源不一致")
    return data, plans, initial


def _path(arm, cfg, data, saved, initial, returning):
    hover, grasp = (arm.space.q(data[k]) for k in ("ik_hover", "ik_grasp"))
    distance = dp.delta(arm.current["jt_cur_pos"], hover)
    print(f"当前与已存预抓位的最大关节差 {distance:.4f}°", flush=True)
    check(distance <= 1.5, "不在原预抓位，不能使用这份回执")
    check(a.close(arm.fk(hover), data["hover"], 1., 1.), "预抓 FK 已变化")
    check(a.close(arm.fk(grasp), data["target"], 1., 1.), "抓取 FK 已变化")
    start, legs = arm.current, []
    if returning:
        check(a.close(arm.fk(initial["q"]), initial["tcp"], 1., 1.), "观察位与当前 FK 不一致")
        moves = [("返回已记录的观察位", initial["q"], saved[0]["z"])]
    else:
        ops = cfg["operation"]
        expected = [grasp, hover, ops[PICK]["pos1"], ops[PLACE]["pos1"], ops[PLACE]["pos2"],
                    ops[PLACE]["pos1"], ops[BACK]["pos1"], ops[BACK]["pos2"]]
        moves = []
        for q, leg in zip(expected, saved[1:], strict=True):
            check(leg["kind"] == "MoveJ" and leg["travel"] and
                  dp.delta(q, leg["end"]["jt_cur_pos"]) < .001 and
                  a.close(arm.fk(q), leg["end"]["tl_cur_pos"], 1., 1.), "原配方或 FK 不符")
            moves.append((leg["name"], q, leg["z"]))
    for name, joints, minimum in moves:
        arm.space = a.Space(cfg, data["box_mm"], minimum, SPEED)
        item = arm.plan(start, name, "MoveJ", joints, travel=True)
        legs.append(item)
        start = item["end"]
    return legs


def resume(opt, log):
    """One manual decision at the saved empty-hand hover, with separate return and task routes."""
    check(not opt.standby and opt.speed == SPEED and
          (opt.dx_mm, opt.dy_mm, opt.dz_mm, opt.delta_z_mm) == (0., 0., 0., 157.848),
          "已存批次禁止覆盖偏置、调整速度或使用待机模式")
    data, plans, initial = _load_checkpoint(opt.resume_from)
    cfg = a.recipe()
    returning = opt.return_observation
    owner = dp.ROOT / "quick_runs" / (RUN_ID + ".claimed.json")
    check(not os.path.lexists(owner), "本批次已授权使用过，禁止重复执行")
    log("source", checkpoint=RUN_ID, return_only=returning)
    hand = None
    try:
        with SettlingArm(a.Space(cfg, data["box_mm"], plans[0]["z"], SPEED), log) as arm:
            arm.dwell(SETTLE)
            arm.require_idle(arm.current)
            steps = _path(arm, cfg, data, plans, initial, returning)
            if not opt.live:
                print("仅预检，未授权动作。", flush=True)
                return
            if returning:
                cmd = _permission(arm, "RETURN", "只返回原观察位。确认空手、无接触、路径净空。不会开合手或继续抓取。")
            else:
                h.sources()
                cmd = _permission(arm, "DESCEND", "确认工件和工装未动，手为空，整条接近路径已核实。将张手、接近并停住。")
            check(dp.delta(arm.require_idle(arm.current)["jt_cur_pos"], data["ik_hover"]) <= 1.5,
                  "预抓位发生变化")
            if not returning:
                hand = h.Hand(log)
                hand.connect()
                arm.guard = hand.check
                arm.require_idle(arm.current)
            dp.save(owner, {"authorization": cmd, "utc": dp.stamp(), "source": RUN_ID})
            arm.allowed = True
            if returning:
                arm.run_leg(steps[0])
                arm.log("observation_complete", q=arm.current["jt_cur_pos"])
                print("已回到观察位，结束。本批不再续抓。", flush=True)
                return
            _hand_target(arm, hand, cmd, 0, .8)
            arm.run_leg(steps[0])
            cmd = _permission(arm, "CLOSE", "仅从防护区外确认三指与机身对准。合爪 250，返回预抓位和 AGV pos1。")
            _hand_target(arm, hand, cmd, 250, 1.)
            arm.run_leg(steps[1])
            arm.run_leg(steps[2])
            cmd = _permission(arm, "PLACE", "确认夹持可靠、放置支承和撤离路径就绪。授权到雕刻机 pos2 后张手并撤离。")
            arm.run_leg(steps[3])
            arm.run_leg(steps[4])
            check(at_target(arm.require_idle(arm.current), steps[4]["end"]), "放置点未核实，禁止松爪")
            _hand_target(arm, hand, cmd, 0, .8)
            for item in steps[5:]:
                arm.run_leg(item)
            arm.require_idle(arm.current)
            arm.guard()
            log("p1_complete", q=arm.current["jt_cur_pos"])
            print("P1 已执行至 RECENTER.pos2，停止。", flush=True)
    finally:
        if hand is not None:
            hand.close()

def capture_sample(rx):
    """Keep the original half-second stationary window for a new camera batch only."""
    deadline = time.monotonic() + IDLE_TIMEOUT
    window = []
    previous = None
    batches = set()
    increments = {}
    while time.monotonic() < deadline:
        check(not rx.error, "相机拍摄前后状态断开")
        rows = rx.drain_packets()
        rx.drain_chunks()
        for row in rows:
            p = checked_packet(row)
            changed = previous is None or previous["packet"]["frame_cnt"] != p["frame_cnt"]
            if previous is not None:
                check(row["connection_id"] == previous["connection_id"] and
                      received(row) >= received(previous), "连接变化或时间倒退")
            if not still_packet(p):
                window.clear()
                batches.clear()
                increments.clear()
            if not changed:
                continue
            previous = row
            if not still_packet(p):
                continue
            if window:
                head = window[0]["packet"]
                if (dp.delta(head["jt_cur_pos"], p["jt_cur_pos"]) > .05 or
                        dp.delta(head["tl_cur_pos"], p["tl_cur_pos"]) > .3):
                    window.clear()
                    batches.clear()
                    increments.clear()
                else:
                    step = str((p["frame_cnt"] - window[-1]["packet"]["frame_cnt"]) & 255)
                    increments[step] = increments.get(step, 0) + 1
            batches.add(row["receive_call_index"])
            window.append(row)
        if window and len(batches) >= 25 and received(window[-1])-received(window[0]) >= 500_000_000:
            row = window[-1]
            p = checked_packet(row)
            return dict(schema="T005_POSE_V1", utc=dp.stamp(), host=dp.HOST, profile=dp.PROFILE,
                        layout=dp.LAYOUT, jt_cur_pos=dp.vec(p["jt_cur_pos"]),
                        tl_cur_pos=dp.vec(p["tl_cur_pos"]), units=["deg", "mm,deg"],
                        flags={k:p[k] for k in (*dp.ZERO,*dp.IDLE,"robot_mode","rbtEnableState")},
                        frame_cnt=p["frame_cnt"], receive_ns=received(row), receive_batches=len(batches),
                        window_ns=received(row)-received(window[0]), increments=increments,
                        counter_loss_free_verified=False, stationary_ok=True, motion_write_count=0,
                        max_joint_span_deg=max(dp.delta(p["jt_cur_pos"], r["packet"]["jt_cur_pos"]) for r in window))
        time.sleep(.004)
    raise TimeoutError("未获得连续静止观测窗口")
