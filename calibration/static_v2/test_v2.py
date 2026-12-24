"""断网、无真实图像的原生会话接线测试。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.episode import Episode, Settings, TOOLS
from rua_harness.runtime.llm import Gateway, Reply
from rua_harness.vision.cameras import Camera
from rua_harness.vision.rgbd import DepthView
from rua_harness.vision.sam3_client import Sam3Client, Segment

from static_wrist import StaticWrist, MODEL, VLM, SAM_URL, _pixel


def _view() -> DepthView:
    k = [[600, 0, 320], [0, 600, 240], [0, 0, 1]]
    cam = Camera.from_cv("wrist", k, np.eye(4), 640, 480)
    return DepthView("wrist", np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 0.5, np.float32),
                     cam, np.zeros((480, 640), bool), frame_id="synthetic")


@pytest.mark.parametrize("bad", [(-1, 2), (640, 2), (1, 480), (0, -1), (0.5, 1), ("7", 5), (True, 4),
                                 (1, 2, 3), (np.nan, 2)])
def test_pixel_rejection(bad: Any) -> None:
    """非法或越界坐标不能取整、裁剪或补全。"""
    with pytest.raises(ValueError):
        _pixel(bad)


def test_offline_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只读会话既无运动开关也无外部控制接口。"""
    session = StaticWrist(_view(), tmp_path)
    monkeypatch.setenv("ALLOW_MOTION", "0")
    with pytest.raises(CallFailed):
        session.dispatch("unavailable_action", (), {})
    monkeypatch.delenv("ALLOW_MOTION")
    with pytest.raises(PermissionError):
        session.dispatch("image", ("wrist",), {})


def test_episode_native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用离线假结果验证真实核、工具协议与首点锁定，不触达服务。"""
    view = _view()
    seen = []

    def _ask(self: Gateway, messages: list[dict], tools: list[dict], **kw: Any) -> Reply:
        assert self.url == VLM + "/chat/completions"
        assert tools == TOOLS and tools[0]["function"]["name"] == "python"
        assert "data:image/jpeg" in str(messages[-1]["content"])
        call = {"id": "test", "function": {"name": "python", "arguments": json.dumps({
            "code": 'm=robot.find("wrist", at=(50, 50))\nrobot.find("wrist", at=(90, 90))'})}}
        return Reply(text="", calls=[call], finish_reason="tool_calls", usage={})

    def _segment(self: Sam3Client, rgb: np.ndarray, **kwargs: Any) -> list[Segment]:
        assert not rgb.any() and kwargs["points"] == [(50, 50)]
        seen.append(kwargs)
        mask = np.zeros((480, 640), bool)
        mask[25:75, 25:75] = True
        return [Segment(mask, 0.8765, (25, 25, 74, 74), 2500)]

    monkeypatch.setenv("ALLOW_MOTION", "0")
    monkeypatch.setattr(Gateway, "ask", _ask)
    monkeypatch.setattr(Sam3Client, "health", lambda self: {"ok": True})
    monkeypatch.setattr(Sam3Client, "segment", _segment)
    st = Settings(api_base=VLM, api_key_file="", model=MODEL, sam3_url=SAM_URL, stream=False, max_turns=1)
    session = StaticWrist(view, tmp_path)
    ep = Episode(session, st, tmp_path / "mock")
    ep.run()
    assert ep.end == "episode_over", ep.errors
    assert session.point and session.point["score"] == 0.8765 and len(seen) == 1
    assert session.point["uv"] == [50, 50] and session.point["camera_xyz_m"] == (-0.225, -0.1583, 0.5)
    assert session.grid.shape == (480, 640, 3) and session.grid.any() and not view.image.any()
    assert (ep.rec.dir / "pictures/001_start_wrist.jpg").exists()
