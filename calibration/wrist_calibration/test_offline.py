"""合成单元测试。既不访问 USB，也不发起任何模型或机器人请求。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from basis import (ALIGNMENT, FPS, HEIGHT, RANDOM_SEED, SERIAL, WIDTH, digest, require_static,
                   save_json)
from observations import profile, read_view
from prepare import build_config
from solve_offline import error, evaluate, fit, rigid, within


def _transform(rvec: list[float], xyz: list[float]) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array(rvec, dtype=float))[0]
    pose[:3, 3] = xyz
    return pose


def _pairs() -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(RANDOM_SEED)
    x = _transform([0.3, -0.1, 0.4], [0.065, -0.045, 0.033])
    base_board = _transform([0.05, 0.1, -0.1], [0.03, 0.12, 0.75])
    records = []
    for i in range(7):
        f = _transform(rng.uniform(-0.6, 0.6, size=3).tolist(),
                       rng.uniform(-0.15, 0.15, size=3).tolist())
        b = np.linalg.inv(f @ x) @ base_board
        records.append({"id": f"synth_{i}", "split": "fit" if i < 5 else "check",
                        "T_base_flange": f.tolist(), "T_cam_board": b.tolist()})
    return x, base_board, records


def _capture_stub(root: Path) -> dict[str, Any]:
    folder = root / "frame_00"
    folder.mkdir()
    d = np.full((HEIGHT, WIDTH), 500, dtype=np.uint16)
    d[50, 50] = 0
    for key in ("raw_z16", "aligned_z16"):
        np.save(folder / f"{key}.npy", d)
    Image.fromarray(np.zeros((HEIGHT, WIDTH, 3), np.uint8)).save(folder / "rgb.png")
    stream = {"image_size": [WIDTH, HEIGHT], "fps": FPS, "format": "format.z16",
              "K": [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
              "coeffs": [0.0] * 5, "model": "distortion.inverse_brown_conrady"}
    info = {"serial": SERIAL, "firmware": "synthetic", "allow_motion": False,
            "depth_scale_m": 0.001, "alignment": ALIGNMENT, "depth": stream, "aligned": stream,
            "color": {**stream, "format": "format.bgr8"},
            "frames": [{"id": folder.name, "sha256": {p.name: digest(p) for p in folder.iterdir()}}]}
    save_json(root / "session.json", info)
    return info


def _case(root: Path) -> tuple[dict[str, Any], Path, np.ndarray]:
    info = _capture_stub(root)
    sha = digest(root / "session.json")
    cfg = root / "synthetic.json"
    save_json(cfg, build_config(info, sha))
    x, base, rows = _pairs()
    f = rigid(rows[-1]["T_base_flange"])
    xyz = (f @ x @ np.array([0.05, -0.05, 0.5, 1.0]))[:3]
    rows[-1].update({"session": ".", "frame_id": "frame_00", "session_sha256": sha,
                     "points": [{"pixel_uv": [380, 180], "independent_base_xyz_m": xyz.tolist()}]})
    request = {"data_kind": "synthetic", "serial": SERIAL, "length_unit": "m",
               "independent_reference_source": "analytic_fixture", "independent_T_base_board": base.tolist(),
               "observations": rows}
    return request, cfg, x


@pytest.mark.parametrize("value", ["1", "", None])
def test_fail_closed(value: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """缺失或打开运动开关均应拒绝。"""
    if value is None:
        monkeypatch.delenv("ALLOW_MOTION", raising=False)
    else:
        monkeypatch.setenv("ALLOW_MOTION", value)
    with pytest.raises(PermissionError):
        require_static()


def test_rigid_and_axis_degeneracy() -> None:
    """镜像、非有限、单轴与样本不足均不能拟合。"""
    for bad in (np.diag([1, 1, -1, 1]), np.full((4, 4), np.nan), np.eye(3)):
        with pytest.raises(ValueError):
            rigid(bad)
    poses = [_transform([0.0, 0.0, theta], [0.0, 0.0, 0.0]) for theta in (0.0, 0.1, 0.2)]
    for n in (2, 3):
        with pytest.raises(ValueError):
            fit([(p, p) for p in poses[:n]])


@pytest.mark.parametrize("limit", [2.0, 3.0, 5.0])
def test_strict_boundary(limit: float) -> None:
    """等于上限、超限或无效数值都不通过。"""
    assert within(limit - 1e-6, limit)
    for bad in (limit, limit + 1e-6, -1, np.nan, np.inf):
        assert not within(bad, limit)


def test_estimate_and_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证非单位旋转、米与毫米换算及相机坐标方向。"""
    monkeypatch.setenv("ALLOW_MOTION", "0")
    req, cfg, x = _case(tmp_path)
    path = tmp_path / "observations.json"
    save_json(path, req)
    before = digest(cfg)
    result = evaluate(path, cfg)
    assert np.allclose(result["candidate_T_flange_cam"], x, atol=1e-8)
    assert result["hand_eye_within_limits"] and result["to_world_within_limit"]
    assert result["max_to_world_mm"] < 0.087 and not result["motion_authorized"]
    assert digest(cfg) == before
    assert json.loads(cfg.read_text())["cameras"][0]["transform"] is None
    too_far = _transform([0, 0, np.deg2rad(2)], [0.003, 0, 0])
    mm, deg = error(too_far, np.eye(4))
    assert not within(mm, 3) and not within(deg, 2)


def test_holdout_is_not_used_for_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """留出集测量有误时只影响留出结果，不能影响拟合值。"""
    monkeypatch.setenv("ALLOW_MOTION", "0")
    req, cfg, x = _case(tmp_path)
    last = req["observations"][-1]
    last["T_cam_board"][0][3] += 0.010
    last["points"][0]["independent_base_xyz_m"][0] += 0.010
    path = tmp_path / "bad.json"
    save_json(path, req)
    result = evaluate(path, cfg)
    assert np.allclose(result["candidate_T_flange_cam"], x, atol=1e-8)
    assert not result["hand_eye_within_limits"] and not result["to_world_within_limit"]


@pytest.mark.parametrize("case", ["duplicate", "reuse", "serial", "units", "zero", "hash", "motion"])
def test_refuse_invalid_observations(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """拒绝重复姿态、错误单位与串号、中心空深度、证据变化和带运动配置。"""
    monkeypatch.setenv("ALLOW_MOTION", "0")
    req, cfg, _ = _case(tmp_path)
    first, last = req["observations"][0], req["observations"][-1]
    if case == "duplicate":
        last["id"] = first["id"]
    elif case == "reuse":
        last["T_base_flange"] = first["T_base_flange"]
    elif case == "serial":
        req["serial"] = "synthetic"
    elif case == "units":
        req["length_unit"] = "mm"
    elif case == "zero":
        last["points"][0]["pixel_uv"] = [50, 50]
    elif case == "hash":
        last["session_sha256"] = "0" * 64
    elif case == "motion":
        cfg2 = tmp_path / "modified.json"
        save_json(cfg2, {**json.loads(cfg.read_text()), "allow_motion": True})
        cfg = cfg2
    path = tmp_path / "invalid.json"
    save_json(path, req)
    with pytest.raises((ValueError, PermissionError)):
        evaluate(path, cfg)


def test_missing_world_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """省略世界参照不能出现通过记录。"""
    monkeypatch.setenv("ALLOW_MOTION", "0")
    req, cfg, _ = _case(tmp_path)
    del req["observations"][-1]["points"]
    path = tmp_path / "incomplete.json"
    save_json(path, req)
    result = evaluate(path, cfg)
    assert result["max_to_world_mm"] is None and result["to_world_within_limit"] is None


def test_tamper_and_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """拒绝被更改的实测帧和不一致的内参。"""
    monkeypatch.setenv("ALLOW_MOTION", "0")
    _capture_stub(tmp_path)
    meta = profile(tmp_path)
    (tmp_path / "frame_00/rgb.png").write_bytes(b"synthetic-corruption")
    with pytest.raises(ValueError):
        read_view(tmp_path, meta, "frame_00", np.eye(4))
    meta["aligned"]["K"][0][0] = 400.0
    (tmp_path / "session.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        profile(tmp_path)


def test_static_pixel_parser() -> None:
    """只接受二维有界坐标，不猜测含歧义的生成结果。"""
    from point_vlm import decode

    assert decode("[0,0]") == (0, 0)
    assert decode("[639, 479]") == (639, 479)
    for bad in ('[{"u": 575, 326, "v": 315]}', "null", "[0,1,2]", "[true,2]", "robot.goto()",
                "[640,0]", "[-1, 20]", "[128,480]", "[420,25.5]", "{\"u\":8,\"v\":9}"):
        assert decode(bad) is None
