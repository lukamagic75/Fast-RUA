"""B-03-V2 单张实测腕图的只读 rua_harness Session，未实例化任何设备或仿真后端。"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.runtime.episode import Episode, Settings, TOOLS
from rua_harness.runtime.records import Records
from rua_harness.runtime.session import Attach, Session
from rua_harness.vision import overlay
from rua_harness.vision.rgbd import DepthScene, DepthView
from rua_harness.vision.sam3_client import Segment

from basis import HEIGHT, WIDTH, SAM_URL, digest, require_static, save_json
from observations import profile, read_view

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "live"
CONFIG = json.loads((HERE / "protocol.json").read_text())
VLM = "http://127.0.0.1:18090/v1"
MODEL = "Fast-RUA-9B-SFT"
PROMPT = CONFIG["instruction"]
PROXY = "rua_harness.benches.muq.proxy"


def _wrist(name: str) -> str:
    if name != "wrist":
        raise ValueError("Only the single wrist RGB-D image is available.")
    return name


def _pixel(value: Any) -> tuple[int, int]:
    raw = np.asarray(value, dtype=object)
    if raw.shape != (2,) or any(isinstance(x, (bool, np.bool_)) or not isinstance(
            x, (int, float, np.integer, np.floating)) for x in raw):
        raise ValueError("The first point is not a numeric (u, v) pair.")
    if not all(np.isfinite(float(x)) and float(x).is_integer() for x in raw):
        raise ValueError("The point was not a pair of finite pixel integers.")
    u, v = map(int, raw)
    if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
        raise ValueError("Point outside original 640x480 image. No clipping allowed.")
    return u, v


def _selected(name: str, args: tuple, kw: dict[str, Any]) -> tuple[int, int]:
    if name == "find":
        _wrist(args[0])
        if args[1] is not None or kw.get("box") is not None:
            raise ValueError("Not a point-only prompt.")
        at, pts, labs = kw.get("at"), kw.get("points"), kw.get("labels")
        if at is not None and pts is None and labs is None:
            return _pixel(at)
        if at is None and pts is not None and len(pts) == 1 and (labs is None or list(labs) == [1]):
            return _pixel(pts[0])
        raise ValueError("Not exactly one positive point.")
    if name == "to_world":
        _wrist(args[0])
        return _pixel(args[1])
    if name == "measure" and isinstance(args[0], (tuple, list)) and len(args[0]) == 2:
        _wrist(args[0][0])
        return _pixel(args[0][1])
    raise ValueError("No single wrist pixel was submitted.")


class LoggedScene(DepthScene):
    """原样调用原版分割，额外留存原始分数，避免展示值舍入。"""

    def segment(self, view: DepthView, **prompt: Any) -> list[Segment]:
        """返回父类的原始排序结果并保留本次候选。

        Args:
            view: 无网格原图。
            **prompt: 原生分割参数。
        """
        self.raw = super().segment(view, **prompt)
        return self.raw


class StaticWrist(Session):
    """把真实归档的 RGB-D 帧接入原生 Episode，只提供无运动感知调用。"""

    bench = "wrist_static"
    proxy = PROXY

    def __init__(self, view: DepthView, directory: Path) -> None:
        super().__init__({"task_name": "wrist_static", "frame_id": view.frame_id})
        self.view = view
        self.directory = directory
        self.scene: LoggedScene | None = None
        self.point: dict[str, Any] | None = None
        self.refused: list[str] = []
        self.grid, _ = overlay.render(view.image, cam="wrist", grid=True)

    def prompt_folder(self) -> str:
        """复用未编辑的六份 muq 系统提示。"""
        return "muq"

    def record_name(self) -> str:
        """每个数据帧使用独立目录与会话。"""
        return self.view.frame_id

    def open(self, settings: Settings, rec: Records, attach: Attach) -> None:
        """绑定只含缓存腕图的本机分割场景。

        Args:
            settings: 本机工具参数。
            rec: Episode 记录器。
            attach: 原生图像回传接口。
        """
        require_static()
        if settings.sam3_url != SAM_URL or settings.api_base != VLM:
            raise ValueError("Local endpoints only.")
        self.attach = attach
        self.scene = LoggedScene(SAM_URL, cams=["wrist"], check_cam=_wrist, log=rec.event)
        self.scene.bind(lambda names: {"wrist": self.view})
        self.perception = True

    def card(self, settings: Settings) -> tuple[str, dict]:
        """给出无坐标答案的纯感知任务卡。

        Args:
            settings: 原有工具设置。
        """
        return PROMPT, {"frame_id": self.view.frame_id, "grid": True, "allow_motion": False}

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        """直接交给 Conversation 原生编码整张像素网格。"""
        return [("wrist", self.grid)]

    def timing_note(self) -> str:
        """标识为不更新的静态图片。"""
        return "the wrist frame is frozen; this is a read-only perception task."

    @property
    def instruction(self) -> str:
        """返回同一固定任务说明。"""
        return PROMPT

    @property
    def over(self) -> bool:
        """首个选点请求即结束，不做换点补救。"""
        return self.point is not None

    @property
    def verdict(self) -> dict[str, Any]:
        """仅表示工具链是否返回掩码，主体命中留在独立评分阶段。"""
        return {"success": bool(self.point and self.point.get("mask_file")),
                "meaning": "point and mask delivered only", "step": 0, "step_limit": 0,
                "observation": self.point, "refused_calls": self.refused, "motion_authorized": False}

    @property
    def step(self) -> None:
        """无动作步进。"""
        return None

    @property
    def step_limit(self) -> int:
        """允许运动步数始终为零。"""
        return 0

    def over_text(self) -> str:
        """通知会话到达首次选点终点。"""
        return "The stationary frame is complete. No further points or actions."

    def _consume(self, name: str, args: tuple, kw: dict) -> Any:
        assert self.scene is not None
        self.point = {"method": name, "uv": None, "mask_file": None, "score": None,
                      "camera_xyz_m": None, "center_depth_m": None, "forwarded": name != "find"}
        try:
            u, v = _selected(name, args, kw)
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            self.point.update(status="invalid_point", diagnostic=str(exc))
            raise CallFailed("ValueError", "Invalid point; the trial has ended.") from exc
        self.point["uv"] = [u, v]
        pos = self.scene.to_world("wrist", (u, v))
        self.point.update(center_depth_m=float(self.view.depth[v, u]),
                          window_depth_m=self.view.depth_at((u, v)), camera_xyz_m=pos.xyz,
                          depth_warning=pos.warning, center_valid=bool(self.view.valid()[v, u]))
        try:
            results = self.scene.find("wrist", at=(u, v))
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            self.point.update(status="sam_error", diagnostic=type(exc).__name__)
            raise CallFailed("ValueError", "SAM3 failed; the first point was retained.") from exc
        self.point.update(raw_count=len(self.scene.raw), returned_count=len(results))
        if results:
            top = results[0]
            raw = next(s for s in self.scene.raw if np.array_equal(s.mask, top.pixels))
            path = self.directory / "mask.png"
            Image.fromarray(top.pixels).save(path)
            self.point.update(status="mask_returned", mask_file=path.name, mask_sha256=digest(path),
                              score=float(raw.score), area_px=int(top.pixels.sum()), box=list(top.box),
                              includes_click=bool(top.pixels[v, u]), prompt=top.prompt)
        else:
            self.point["status"] = "sam_empty"
        return pos if name == "to_world" else results

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        """只响应白名单内的原图感知，不存在控制端或执行器。

        Args:
            name: 原生 proxy 传入的调用名。
            args: 位置参数。
            kwargs: 关键字参数。
        """
        require_static()
        if self.over:
            raise Stop(self.over_text())
        if name in {"find", "measure", "to_world"}:
            return self._consume(name, args, kwargs)
        if name == "look" and args[0] in ("wrist", "all"):
            rendered, _ = overlay.render(self.view.image, cam="wrist", grid=bool(kwargs.get("grid", False)))
            self.attach("look", rendered, "look: wrist (grid)" if kwargs.get("grid") else "look: wrist")
            return "Wrist image attached."
        if name in {"image", "depth", "camera"} and args[0] == "wrist":
            if name == "camera":
                return self.view.camera.info()
            return (self.view.image if name == "image" else self.view.depth).copy()
        if name == "task":
            return PROMPT
        if name == "state":
            return "Read-only RGB-D frame. No controller is connected."
        self.refused.append(name)
        raise CallFailed("NotExecuted", "No such operation in the offline wrist session.")

    def conclude(self, timeout_s: float) -> dict[str, Any]:
        """返回采集状态，不读取任何参考掩码。

        Args:
            timeout_s: 原生接口保留的超时参数。
        """
        return self.verdict

    def close(self) -> None:
        """释放本地 SAM3 客户端。"""
        if self.scene is not None:
            self.scene.close()


def main() -> None:
    """完整性检查通过后，将同一组三帧分别送入独立原生 Episode。"""
    require_static()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    random.seed(CONFIG["seed_host"])
    np.random.seed(CONFIG["seed_host"])
    if CONFIG["allow_motion"] is not False or CONFIG["vlm"] != VLM or CONFIG["sam"] != SAM_URL:
        raise ValueError("Endpoint or no-motion configuration mismatch.")
    if os.environ.get("OPENAI_API_KEY") != "local-only":
        raise PermissionError("Use only the local placeholder.")
    if "mujoco" in sys.modules or "pyrealsense2" in sys.modules:
        raise RuntimeError("No device or simulator modules permitted.")
    root = Path.cwd()
    if (root / "EXPERIMENTS.csv").read_bytes() != (HERE / "ledger_before.csv").read_bytes():
        raise ValueError("Ledger changed.")
    if "B-03-V2," in (root / "EXPERIMENTS.csv").read_text():
        raise ValueError("Already recorded.")
    meta = profile(DATA)
    if [f["id"] for f in meta["frames"]] != CONFIG["frames"]:
        raise ValueError("Wrong observation set.")
    with httpx.Client(trust_env=False, timeout=10) as conn:
        ready = conn.get("http://127.0.0.1:18090/").raise_for_status().json()
        if not ready["ready"] or ready["model"] != MODEL or ready["upstream"] != "http://127.0.0.1:18080/v1/chat/completions":
            raise RuntimeError("Wrong model or upstream.")
        if not conn.get(SAM_URL + "/health").raise_for_status().json()["ok"]:
            raise RuntimeError("Local SAM3 unavailable.")
    st = Settings(api_base=VLM, model=MODEL, api_key_file="", sam3_url=SAM_URL, ladder=False,
                  responses=False, stream=False, max_turns=CONFIG["max_turns"], budget_s=CONFIG["budget_s"],
                  nudges=CONFIG["nudges"], jpeg_quality=CONFIG["jpeg_quality"], images_max=12, images_low=8)
    directory = HERE / "prediction"
    directory.mkdir(mode=0o700)
    save_json(directory / "tools.json", TOOLS)
    summary = []
    for row in meta["frames"]:
        name = row["id"]
        frame = directory / name
        frame.mkdir()
        view = read_view(DATA, meta, name, np.eye(4))
        session = StaticWrist(view, frame)
        episode = Episode(session, st, frame / "harness")
        episode.run()
        result = json.loads((episode.rec.dir / "result.json").read_text())
        if "mujoco" in sys.modules or "pyrealsense2" in sys.modules:
            raise RuntimeError("Unexpected device library loaded.")
        item = {"frame": name, "rgb_sha256": row["sha256"]["rgb.png"],
                "aligned_sha256": row["sha256"]["aligned_z16.npy"], "grid_sha256": None,
                "turns": result["turns"], "cells": result["cells"], "end": result["end"],
                "tool_calls": result["robot_calls"], "obs": session.point, "refused": session.refused,
                "harness_dir": str(episode.rec.dir.relative_to(HERE)),
                "result_sha256": digest(episode.rec.dir / "result.json")}
        images = list((episode.rec.dir / "pictures").glob("001_start_wrist.jpg"))
        if images:
            item["grid_sha256"] = digest(images[0])
        save_json(frame / "receipt.json", item)
        summary.append(item)
        logging.warning("%s end=%s turns=%d tools=%s observation=%s", name, result["end"],
                        result["turns"], result["robot_calls"], session.point)
    save_json(HERE / "predictions.json", summary)
    save_json(HERE / "prediction_lock.json", {str(f.relative_to(HERE)): digest(f)
              for f in [HERE/"predictions.json", HERE/"protocol.json", HERE/"static_wrist.py",
                        HERE/"ledger_before.csv", *sorted(directory.rglob("*"))] if f.is_file()})


if __name__ == "__main__":
    main()
