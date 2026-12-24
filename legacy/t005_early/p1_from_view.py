"""Exclusive foreground P1 cycle at the verified observation position; never moves to start."""
import io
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
from p1_once import Cycle, decode_mask, SOURCE, PINS

OBS = "20261220_171759_b0b99e5c"
VIEW = {
    "events.jsonl": "e495ee1388f44a4bb0d56762b974a102f09ecef90a63f2247b0636e4c9267935",
    "reference.json": "17606cc80d2b21db3e22ef487bd9408a15478b29337ff60b17f289d5906b6cdf",
    "capture.json": "26f28a0bb8949b83fecf1f36a77b0a7fb5854cd77da5a24f1e5a768882a7772a",
    "surface.json": "d7e31800671e984d22f5653c4720a6f7b741176f6bd640bd03c57a1ea99e08e4",
    "mask.png": "598d5fd312c61655939e14f7f4c162614cc0a5ee14248fd4c3cc6d62d22d0597",
    "rgb.png": "d54ba0fda09ca521413205c72969a844ec194eea1f5aee58db06e684061bf672",
    "aligned_z16.npy": "90df4fc2095a523325fd317a9b861d760faa6f02ca85d725ed7fa94833189d00",
}
PRIOR = dict(PINS, **{"rgb.png":"b9c36c47fe53836939b5462aeba06f905bf65aee55af7de2ddc1d5fc40ea8558",
                      "aligned_z16.npy":"b81ce046a7641431e9d14b231850962fae4c1dc749fb944bb7c7deb0c4f0797a"})


def load_view(folder, pins):
    raw = {name: dp.local_file(folder / name, digest) for name,digest in pins.items()}
    ev = [dp.strict_json(x) for x in raw["events.jsonl"].splitlines() if x.strip()]
    cam = dp.strict_json(raw["capture.json"])
    depth = np.load(io.BytesIO(raw["aligned_z16.npy"]), allow_pickle=False)
    gray = cv2.imdecode(np.frombuffer(raw["rgb.png"], np.uint8), cv2.IMREAD_GRAYSCALE)
    check(gray is not None and depth.shape == gray.shape == (480,640) and depth.dtype == np.uint16, "图像格式不符")
    return dict(cam=cam, z=depth*cam["scale"], image=gray, mask=decode_mask(raw["mask.png"]),
                point=dp.strict_json(raw["surface.json"]), ref=dp.strict_json(raw["reference.json"]),
                events=ev, legs=[r for r in ev if r["event"]=="plan" and r["name"]!="空手回观察位"])


def same_surface(old, new, pixel, cfg):
    u, v = pixel
    check(2 <= u < 638 and 2 <= v < 478, "点在图像边界")
    window = np.s_[v-2:v+3, u-2:u+3]
    points = []
    for item in (old, new):
        z = item["z"][window]
        check(item["mask"][window].all() and .20 <= z.min() <= z.max() <= .40 and np.ptp(z) <= .010,
              "对照像素缺深度或不在完整机身表面")
        cam = item["cam"]
        ray = np.linalg.solve(cam["K"], [u,v,1.]) * np.median(z) * 1000
        pose = cam["before"]["tl_cur_pos"]
        E = np.array(cfg["camera_in_tool_m"])
        points.append(a.rotation(pose).apply(E[:3,:3]@ray + 1000*E[:3,3]) + pose[:3])
    return math.dist(*points)


class ObservationCycle(Cycle):
    def __enter__(self):
        a.front()
        self.claim = self.run.parent / (OBS + ".claimed.json")
        check(not os.path.lexists(self.claim), "此观察位批次已经消耗，未重复执行")
        claim = dp.strict_json(dp.local_file(self.run.parent / (SOURCE+".claimed.json"),
            "e7dd25cad05f986db74e73afce9a3e5139afda2058ee4ac4dc2a6ddc39d79517"))
        check(claim["run"] == OBS and claim["source"] == SOURCE, "回位批次关联不符")
        self.views = [load_view(self.run.parent / name, pins) for name,pins in [(SOURCE,PRIOR),(OBS,VIEW)]]
        ev = self.views[-1]["events"]
        check([r["name"] for r in ev if r["event"]=="intent"] == ["空手回观察位"]
              and [r["name"] for r in ev if r["event"]=="arrived"] == ["空手回观察位"]
              and any(r["event"]=="observation_complete" for r in ev)
              and not any(r["event"]=="finger_attempt" for r in ev)
              and ev[-1]["event"]=="abort" and ev[-2]["event"]=="repeat_check", "上批未在观察位结束")
        self.log("source_observation", source=OBS, new_authorization_required=True)
        return self

    def begin(self, cfg, box, rua, vision):
        check(not self.begun, "仅允许一个新拍批次")
        self.cfg, self.box = cfg, box
        h.sources()
        oq,ot,pin = a.read_pose(rua.POSE)
        self.observation = dict(jt_cur_pos=oq,tl_cur_pos=ot)
        check(pin==rua.POSE_SHA, "观察位身份变化")
        for view in self.views:
            p.check_fresh_plan(view["legs"])
            check(len(view["legs"])==9 and dp.delta(view["ref"]["box_mm"],box)<=.1
                  and a.matches(view["cam"]["before"],self.observation), "观察位记录或边界变化")
        with p.SettlingArm(a.Space(cfg,box,self.views[-1]["legs"][0]["z"],10),self.log) as arm:
            check(a.matches(arm.require_idle(arm.current),self.observation), "当前不在观察位")
        self.begun = True
        self.start = time.monotonic()

    def compare(self, pre, stamp, legs, target):
        check(self.begun and not self.consumed and self.start < stamp <= time.monotonic()
              and a.matches(pre,self.observation), "非本次拍摄或观察位有变化")
        self.consumed = True
        p.check_fresh_plan(legs)
        new = load_view(self.run, {k:None for k in VIEW})
        check(new["cam"]["monotonic"]==stamp and a.matches(new["cam"]["after"],self.observation)
              and len(legs)==9 and new["ref"]["grasp_ok"] and not new["ref"]["fallback"]
              and dp.delta(new["ref"]["target"],target)<.001, "采集、逆解或路径不符")
        pt = new["point"]["pixel"]
        for old in self.views:
            check(old["cam"]["K"]==new["cam"]["K"] and old["cam"]["scale"]==new["cam"]["scale"],"内参变化")
            mask = old["mask"]
            iou = float((mask & new["mask"]).sum() / (mask | new["mask"]).sum())
            starts = cv2.goodFeaturesToTrack(old["image"],200,.02,6,mask=mask.astype(np.uint8)*255)
            check(starts is not None and len(starts)>=30, "机身对照特征不足")
            ends, ok, _ = cv2.calcOpticalFlowPyrLK(old["image"],new["image"],starts,None)
            disp = np.linalg.norm((ends-starts).reshape(-1,2)[ok.ravel()==1],axis=1)
            check(len(disp) >= max(30, len(starts)*.8), "机身特征跟踪不足")
            shift = float(np.quantile(disp,.95))
            diff = max(same_surface(old,new,uv,self.cfg) for uv in (pt,old["point"]["pixel"]))
            self.log("surface_check", iou=iou, flow95_px=shift, matching_pixel_mm=diff, pixel=pt)
            check(iou >= .95 and shift <= 5 and diff <= 3, "机身轮廓或同像素三维表面变化，取消")
        ref = min(self.views, key=lambda old:math.dist(pt,old["point"]["pixel"]))
        check(math.dist(pt,ref["point"]["pixel"])<=5 and a.close(target,ref["ref"]["target"],3,.1)
              and all(n["name"]==o["name"] and dp.delta(n["end"]["jt_cur_pos"],o["end"]["jt_cur_pos"])<=(4 if i<3 else .001)
              and a.close(n["end"]["tl_cur_pos"],o["end"]["tl_cur_pos"],3 if i<3 else .1,.15)
              for i,(n,o) in enumerate(zip(legs,ref["legs"],strict=True))), "新目标超出已核机身区域或构型变化")
        def recent():
            check(0<=time.monotonic()-stamp<120, "图像过期，取消")
        print("本次打点图", self.run/"review.png", flush=True)
        os.startfile(str(self.run/"review.png"))
        print("\n===== 整个 P1，仅确认一次。预抓和合爪前不会暂停 =====", flush=True)
        print("10% 预抓、接近、合爪 250、回撤、搬运、雕刻位放置张手、撤至 RECENTER.pos2。", flush=True)
        print("确认机身打点、夹爪空载张开、夹取与放置面、全程净空、现场防护就绪、人员在防护区外。", flush=True)
        recent()
        self.enter("本次回车授权上述全部动作。Ctrl+C 中止，不自动松爪", "P1_ONCE", recent)
        recent()
        self.approved = time.monotonic()
        dp.save(self.claim, dict(authorization="P1_ONCE", utc=dp.stamp(), source=OBS, run=self.run.name))
        self.log("operator",action="P1_ONCE",method="Enter")
        self.hand.connect()
