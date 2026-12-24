"""One operator-authorized P1 cycle from the specific stopped, empty pre-grasp."""
import math
import os
import time

import cv2
import numpy as np

import arm_io as a
import dump_pose as dp
import hand_io as h
import p1_checkpoint as p
from dump_pose import require as check

SOURCE = "20261220_171034_bc6e8613"
PINS = {
    "events.jsonl": "678cec141e092b177a3cd4061841fbba9f4985b0a6678f376ade63476d2a11ff",
    "reference.json": "9e78a688bb4e7f9953946c1de6426ea6b447fe6f4b6a006b72f4a7a803e07644",
    "capture.json": "8e649a103f2d20189f656cb16f81adef2e0763be28fe1ae56e5414b2e980bcbe",
    "surface.json": "b9405670c2ef58d77076055993f937aaa4a865c835cc216c00bf50f42a48b3ff",
    "mask.png": "59179e19ad29e56f0eac6546089194f55a877f5db3f8ab0844d2409b4376b4d7",
}


def decode_mask(blob):
    m = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)
    check(m is not None and m.shape == (480, 640), "掩码形状不符")
    return m > 0


class Cycle:
    def __init__(self, opt, run, log, enter):
        check(opt.live and opt.cycle_once and opt.speed == 10 and not opt.standby and
              not opt.return_observation and opt.resume_from is None and not opt.preview and
              (opt.dx_mm, opt.dy_mm, opt.dz_mm, opt.delta_z_mm) == (0., 0., 0., 157.848),
              "仅接受本轮 P1 单次授权，禁止恢复旧目标或覆盖参数")
        self.run, self.log, self.enter = run, log, enter
        self.hand = h.Hand(log)
        self.claim = run.parent / (SOURCE + ".claimed.json")
        self.begun = self.completed_return = self.consumed = False

    def __enter__(self):
        a.front()
        check(not os.path.lexists(self.claim), "源批次已经使用，禁止重复动作")
        raw = {key: dp.local_file(self.run.parent / SOURCE / key, digest) for key, digest in PINS.items()}
        ev = [dp.strict_json(x) for x in raw["events.jsonl"].splitlines() if x.strip()]
        self.prev = dp.strict_json(raw["reference.json"])
        self.camera = dp.strict_json(raw["capture.json"])
        self.surface = dp.strict_json(raw["surface.json"])
        self.mask = decode_mask(raw["mask.png"])
        self.old = [r for r in ev if r["event"] == "plan"]
        p.check_fresh_plan(self.old)
        check(len(self.old) == 9 and self.prev["grasp_ok"] and not self.prev["fallback"]
              and [e["name"] for e in ev if e["event"] == "intent"] == ["预抓"]
              and [e["name"] for e in ev if e["event"] == "arrived"] == ["预抓"]
              and [e["target"] for e in ev if e["event"] == "finger_attempt"] == [0, 0, 0]
              and ev[-2]["event"] == "stop" and ev[-2]["observed_stopped"] is True
              and ev[-2]["unresolved"] is False and ev[-1]["event"] == "abort",
              "源批次未在预抓位明确停止")
        self.log("restart_source", source=SOURCE, mode="single_enter_new_observation")
        return self

    def __exit__(self, typ, exc, tb):
        self.hand.close()

    def opened(self):
        rows = self.hand.check()
        check(not self.hand.holding and p.hand_open([r[2] for r in rows]), "空载开度变化，停止")
        return rows

    def stable_open(self, arm):
        arm.require_idle(arm.current)
        prior = self.opened()
        start = time.monotonic_ns()
        n = 0
        while time.monotonic_ns() - start < 1_500_000_000:
            arm.latest()
            rows = self.opened()
            if h.after_all(rows, prior, start):
                prior = rows
                n += 1
                if n >= 5:
                    self.log("open_verified", hall=[r[2] for r in rows], sets=n)
                    return
            time.sleep(.006)
        raise TimeoutError("没有连续五组三指张开反馈")

    def begin(self, cfg, box, rua, vision):
        check(not self.begun and dp.delta(box, self.prev["box_mm"]) <= .1, "重复启动或 FK 边界变化")
        self.cfg, self.box = cfg, box
        h.sources()
        oq, ot, pin = a.read_pose(rua.POSE)
        self.observation = dict(jt_cur_pos=oq, tl_cur_pos=ot)
        check(pin == rua.POSE_SHA and a.matches(self.old[0]["start"], self.observation)
              and a.matches(self.camera["before"], self.observation), "观察位来源不一致")
        rua.pre()
        import pyrealsense2 as rs
        with vision.color_lock():
            cams = [c for c in rs.context().query_devices()
                    if "D435I" in c.get_info(rs.camera_info.name).upper()]
            check(len(cams) == 1, "相机数量不符")
            vision.camera_id(cams[0].get_info(rs.camera_info.serial_number))
        del cams
        with p.SettlingArm(a.Space(cfg, box, self.old[0]["z"], 10), self.log) as arm:
            check(a.matches(arm.current, self.old[0]["end"]), "已不在本次预抓位，禁止回程")
            arm.require_idle(self.old[0]["end"])
            back = arm.plan(arm.current, "空手回观察位", "MoveJ", oq, travel=True)
            check(a.matches(back["end"], self.observation), "回程 FK 与观察位不符")
            print("\n===== P1 仅一次回车，整轮执行，后续不再等待输入 =====", flush=True)
            print("10% 空手回观察位 → 新拍 RUA 和路径检查 → 预抓、接近、合爪 250 → 回撤搬运 → 雕刻机放置张手 → RECENTER.pos2。", flush=True)
            print("确认本机空手张开、无接触，粉色飞机在原位，放置面就绪，工装及全程净空，人员在防护区外。", flush=True)
            print("定位变化、反馈异常或 Ctrl+C 将中止，不自动松爪或重试。", flush=True)
            self.enter("仅在现场条件全部满足时授权整轮 P1，取消请按 Ctrl+C", "P1_ONCE", arm.latest)
            arm.require_idle(self.old[0]["end"])
            check(a.matches(arm.current, self.old[0]["end"]), "确认前预抓位变化")
            dp.save(self.claim, dict(authorization="P1_ONCE", utc=dp.stamp(), source=SOURCE, run=self.run.name))
            self.begun = True
            self.approved = time.monotonic()
            self.log("operator", action="P1_ONCE", method="Enter")
            self.hand.connect()
            arm.guard = self.opened
            self.stable_open(arm)
            check(time.monotonic()-self.approved < 10, "回程前等待过长")
            arm.allowed = True
            arm.run_leg(back)
            arm.require_idle(self.observation)
            self.stable_open(arm)
            self.completed_return = True
            self.log("observation_complete", q=arm.current["jt_cur_pos"])
        print("观察位已停稳。重新拍照、定位、检查完整路径。", flush=True)

    def compare(self, pre, stamp, legs, target):
        check(self.begun and self.completed_return and not self.consumed, "整轮授权状态不符")
        self.consumed = True
        check(self.approved < stamp <= time.monotonic() and a.matches(pre, self.observation),
              "本次采集时标或观察位不符")
        p.check_fresh_plan(legs)
        cam = dp.strict_json(dp.local_file(self.run / "capture.json"))
        point = dp.strict_json(dp.local_file(self.run / "surface.json"))
        new_mask = decode_mask(dp.local_file(self.run / "mask.png"))
        iou = float(np.count_nonzero(self.mask & new_mask) / np.count_nonzero(self.mask | new_mask))
        drift = math.dist(target[:3], self.prev["target"][:3])
        pixels = math.dist(self.surface["pixel"], point["pixel"])
        self.log("repeat_check", mask_iou=iou, drift_mm=drift, pixels=pixels, pixel=point["pixel"],
                 depth=point["z_m"], target=target, stamp=stamp)
        check(cam["K"] == self.camera["K"] and cam["scale"] == self.camera["scale"]
              and cam["monotonic"] == stamp and a.matches(cam["after"], self.observation)
              and iou >= .95 and pixels <= 5. and drift <= 3. and a.close(target, self.prev["target"], 3., .1),
              "相机或重新定位结果变化，停留观察位")
        check(len(legs) == len(self.old) and all(new["name"] == old["name"] and
              dp.delta(new["end"]["jt_cur_pos"], old["end"]["jt_cur_pos"]) <= (4. if i < 3 else .001)
              and a.close(new["end"]["tl_cur_pos"], old["end"]["tl_cur_pos"], 3. if i < 3 else .1, .15)
              for i, (new, old) in enumerate(zip(legs, self.old, strict=True))),
              "路径与前批构型不一致，不继续")
        print(f"新定位复核通过。目标差 {drift:.2f} mm，掩码重合 {iou:.3f}。10% 执行 P1。", flush=True)

    def grip_sample(self):
        dev = self.hand.dev
        with dev._status_lock:
            rows = self.hand.check()
            now = time.monotonic_ns()
            positions = [row[2] for row in rows]
            currents = [dev.status[i]["current"] for i in h.IDS]
            touch = []
            for i in h.IDS:
                ns, force = dev.telemetry.contact.get(i, (0, 0.))
                touch.append(force if 0 <= now - ns <= h.AGE_NS and math.isfinite(force) else None)
        check(self.hand.holding and all(80 < x <= 255 for x in positions), "夹持开度异常")
        # Require repeatable contact or a loaded motor stopped short of the close target.
        contacts = sum((f is not None and f > 0) or (x < 245 and abs(c) > 0)
                       for x, c, f in zip(positions, currents, touch, strict=True))
        return rows, positions, currents, touch, contacts

    def verify_grip(self, arm):
        arm.require_idle(arm.current)
        prior = self.hand.check()
        start = time.monotonic_ns()
        n, first = 0, None
        last = None
        while time.monotonic_ns() - start < 3_000_000_000:
            arm.latest()
            rows, pos, amps, force, contacts = self.grip_sample()
            if h.after_all(rows, prior, start):
                prior = rows
                last = dict(hall=pos, current=amps, tactile=force, contacts=contacts)
                if contacts < 2:
                    n, first = 0, None
                else:
                    if first is None or dp.delta(pos, first) > 5:
                        n, first = 0, pos
                    n += 1
                    if n >= 5:
                        self.log("grip_observed", sets=n, **last)
                        self.last_contact = time.monotonic_ns()
                        self.gripped = pos
                        arm.guard = self.carrying
                        return
            time.sleep(.005)
        self.log("grip_unverified", last=last)
        raise RuntimeError("未取得连续五组稳定夹持与接触反馈，保持原位，不提起、不松爪")

    def carrying(self):
        _, pos, _, _, contacts = self.grip_sample()
        check(dp.delta(pos, self.gripped) <= 15, "夹持开度变化")
        now = time.monotonic_ns()
        if contacts >= 2:
            self.last_contact = now
        check(now - self.last_contact <= h.AGE_NS, "搬运中缺少接触反馈")

    def execute(self, pre, stamp, legs, target):
        self.compare(pre, stamp, legs, target)
        def fresh():
            check(0 <= time.monotonic() - stamp < 120 and time.monotonic() - self.approved < 120,
                  "采集或单次授权过期")
        fresh()
        with p.SettlingArm(a.Space(self.cfg, self.box, legs[0]["z"], 10), self.log) as arm:
            check(a.matches(arm.current, pre) and a.matches(arm.current, legs[0]["start"]), "拍摄后姿态变化")
            arm.guard = self.opened
            self.stable_open(arm)
            fresh()
            arm.allowed = True
            arm.run_leg(legs[0])
            self.stable_open(arm)
            fresh()
            arm.run_leg(legs[1])
            arm.require_idle(legs[1]["end"])
            self.stable_open(arm)
            fresh()
            p._hand_target(arm, self.hand, "CLOSE", 250, 1.)
            self.verify_grip(arm)
            for leg in legs[2:4]:
                arm.run_leg(leg)
            self.verify_grip(arm)
            for leg in legs[4:6]:
                arm.run_leg(leg)
            arm.require_idle(legs[5]["end"])
            check(legs[5]["name"] == p.PLACE+".pos2" and a.matches(arm.current, legs[5]["end"]),
                  "未核实雕刻机放置位，禁止松爪")
            self.carrying()
            p._hand_target(arm, self.hand, "PLACE", 0, .8)
            arm.guard = self.opened
            self.stable_open(arm)
            for leg in legs[6:]:
                arm.run_leg(leg)
            arm.require_idle(legs[-1]["end"])
            self.stable_open(arm)
            self.log("p1_complete", q=arm.current["jt_cur_pos"], tcp=arm.current["tl_cur_pos"])
            print("本轮程序已完成，已在 RECENTER.pos2 停稳。请从防护区外确认实物结果。", flush=True)
