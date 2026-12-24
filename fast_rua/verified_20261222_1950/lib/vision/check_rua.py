"""D027 新批次只读核对。只检查本地文件，禁止将结果解释为现场许可。"""
from __future__ import annotations

import argparse
import io
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from packet import ARCHIVE, FRAMES, LIMIT, SAFE, need, pack, read, sha, validate
from vision import evaluate

PROMPT = "9584c18859f7b1138fb5910614786be576456cea486b9d7916c94d35eeaab1fa"
ARCHIVE_RGB = {
    "f718dd6148efbecac970271a57ed328ed3f4a7d1143e65373d77571e7c277789",
    "cf3e3735b5ab9c65d9c8b94005c5e82458603f181cb4d30d2048619db9aba92f",
    "940b6cb141a0a5a0a6d907f702ef0835bff12506bf78ee4f070cd51b706bdd0e",
}


def _batch(root: Path, pin: str, serial: str) -> tuple[dict, dict[str, bytes]]:
    need(pin != ARCHIVE and re.fullmatch("[a-f0-9]{64}", pin) is not None, "pin or archive")
    need((root / "session.json.sha256").read_text("ascii").split() == [pin, "session.json"], "sidecar")
    parts = read(root)
    info = validate(parts, pin)
    need(serial.isdecimal() and info["serial"] == serial and "D435I" in info["name"].upper(), "device")
    frames = info["frames"]
    times = [datetime.fromisoformat(f["host_utc"]) for f in frames]
    need(all(t.tzinfo is not None for t in times) and times[0] < times[1] < times[2], "host clock")
    for stream in ("color", "raw_depth", "aligned"):
        stamps = [f[stream] for f in frames]
        need(len({v["domain"] for v in stamps}) == 1 and
             all(x["timestamp_ms"] < y["timestamp_ms"] for x, y in zip(stamps, stamps[1:])), "stream clock")
    need(not ARCHIVE_RGB.intersection(f["sha256"]["rgb.png"] for f in frames), "008 RGB replay")
    need(len({tuple(f["sha256"][k] for k in ("rgb.png", "raw_z16.npy", "aligned_z16.npy"))
              for f in frames}) == 3, "duplicate frame")
    return info, parts


def _gate(parts: dict[str, bytes], info: dict, row: dict, mask: bytes) -> None:
    prefix = row["frame"] + "/"
    need(sha(mask) == row["mask_sha256"] and mask[:8] == b"\x89PNG\r\n\x1a\n"
         and mask[16:24] == b"\0\0\x02\x80\0\0\x01\xe0", "mask hash or dimensions")
    m = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_GRAYSCALE)
    need(m is not None and m.shape == (480, 640), "mask")
    rgb = cv2.imdecode(np.frombuffer(parts[prefix + "rgb.png"], np.uint8), 1)[:, :, ::-1].copy()
    z = np.load(io.BytesIO(parts[prefix + "aligned_z16.npy"]), allow_pickle=False)
    z = z.astype(np.float32) * info["depth_scale_m"]
    actual = evaluate(rgb, z, np.asarray(info["color"]["K"]), m > 0, row["uv"])
    g = row["gate"]
    need(all(g[k] == actual[k] for k in ("seed", "code", "pixel", "reasons")), "V2 decision")
    if actual["code"] == "OK":
        xyz = np.asarray(g["xyz"], dtype=float)
        need(xyz.shape == (3,) and np.allclose(xyz, actual["xyz"], atol=1e-7, rtol=0), "XYZ")
    else:
        need(g["xyz"] is None, "rejected with XYZ")


def check(root: Path, pin: str, serial: str, client: Path | None = None, spark: Path | None = None) -> dict:
    """复核单批输入，或连同 Windows 和 Spark 独立回执一起核对。

    Args:
        root: 原始三帧所在目录。
        pin: 第二人独立留存的 session.json SHA256。
        serial: 当场独立核对的相机序号。
        client: 可选的 Windows 原始回包目录，须含实际返回的掩码。
        spark: 可选的 Spark 原始 receipt.json，须与 client 同时提供。

    Returns:
        仅含证据完整性及逐帧结论的摘要，不输出控制值。
    """
    need((client is None) == (spark is None), "both receipts required")
    info, parts = _batch(root, pin, serial)
    payload = pack(parts)
    need(len(payload) <= LIMIT, "input size")
    if client is None or spark is None:
        return dict(status="INPUT_ONLY", frames=3, inference_verified=False)
    req = json.loads((client / "request.json").read_bytes())
    win = json.loads((client / "receipt.json").read_bytes())
    srv = json.loads(spark.read_bytes())
    folder = client / "reply"
    files = {"result.json": (folder / "result.json").read_bytes()}
    res = json.loads(files["result.json"])
    need(win["platform"] == "win32" and req["mode"] == win["mode"] == res["mode"] == "site", "site only")
    need(req["session_sha256"] == pin and re.fullmatch("[a-f0-9]{32}", req["nonce"]) is not None, "request")
    digest = sha(payload)
    for obj in (win, srv, res):
        need(obj["nonce"] == req["nonce"] and obj["session_sha256"] == pin and
             obj["input_sha256"] == digest, "binding")
        need(all(type(obj[k]) is type(v) and obj[k] == v for k, v in SAFE.items()), "safety")
    need(res["prompt_sha256"] == PROMPT and res["model"] == "Fast-RUA-9B-SFT", "model")
    need([r["frame"] for r in res["frames"]] == list(FRAMES), "order")
    need([r["gate"]["code"] for r in res["frames"]] == win["codes"], "codes")
    for row in res["frames"]:
        key = row["frame"] + "/mask.png"
        path = folder / key
        if row["status"] == "mask_returned":
            need(path.resolve() == folder.resolve() / key and path.stat().st_size < 1_500_000, "mask file")
            files[key] = path.read_bytes()
            _gate(parts, info, row, files[key])
        else:
            g = row["gate"]
            need(row["status"] in ("no_point", "invalid_point", "sam_error", "sam_empty")
                 and not path.exists() and row["mask_sha256"] is None and g["code"] == "NO_MASK"
                 and g["reasons"] == ["NO_MASK"] and g["xyz"] is None and g["pixel"] is None, "no mask")
    reply = pack(files)
    need(sha(reply) == win["reply_sha256"] == srv["reply_sha256"] and
         sha(files["result.json"]) == win["result_sha256"] == srv["result_sha256"], "response")
    need(win["request_bytes"] == len(payload) + 160 and win["reply_bytes"] == len(reply) + 64, "size")
    times = win["stage_ns"]
    a, b, c, d, e = times
    need(all(type(t) is int and t >= 0 for t in times) and times == sorted(times)
         and e - b == win["e2e_ns"] and d - c == win["ssh_ns"] > 0 and b - a == win["fixture_ns"], "clock")
    return dict(status="RECEIPTS_MATCH_ONLY", codes=win["codes"], candidates=win["codes"].count("OK"),
                frame_status=[r["status"] for r in res["frames"]],
                e2e_ms=(e - b) / 1e6, motion_write_count=0, release=False)


def main() -> int:
    """从命令行读取本地证据，仅记录非敏感摘要和失败类别。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--spark", type=Path)
    args = parser.parse_args()
    try:
        result = check(args.capture, args.pin, args.serial, args.client, args.spark)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, EOFError, cv2.error) as err:
        logging.error("REJECT %s", type(err).__name__)
        return 1
    logging.info("%s", json.dumps(result))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
