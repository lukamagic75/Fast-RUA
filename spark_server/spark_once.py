"""One new batch via authenticated peer SSH. No old socket or worker is modified."""
from __future__ import annotations

import argparse
import json
import logging
import os
import pwd
import socket
import struct
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("FAST_RUA_ROOT", "."))
BASE = Path(__file__).resolve().parent
OLD = ROOT / ".scratch/rua_win_1217"
sys.path[:0] = [str(BASE), str(OLD)]
from contract import SYN_PACKET, SYN_PIN, SYN_SERIAL, TARGET, WIRE, batch, claim, save
from packet import ARCHIVE, FILES, LIMIT, SAFE, encode, need, pack, sha, unpack

ADDRESS = b"\0t004.rua.final.1217"
SOCKET_TTL = 2400
WORKER_PIN = "2ff45ae3bf5309ad5a1207c84a56e9f07ce9dc09d4148abd1111abb407684c3c"


def _process(data: bytes, mode: str, pin: str) -> tuple[bytes, Path]:
    import numpy as np
    need(sha((OLD / "worker.py").read_bytes()) == WORKER_PIN, "worker")
    import worker
    need(Path(worker.__file__).resolve() == OLD/"worker.py", "worker path")
    need(160 < len(data) <= LIMIT + 160 and data[32:96] == pin.encode(), "pin")
    nonce = data[:32].decode("ascii")
    body = data[160:]
    need(sha(body).encode() == data[96:160], "packet")
    parts = unpack(body, FILES)
    need(body == pack(parts) and sha(parts["session.json"]) == pin, "session")
    if mode == "synthetic":
        need(sha(body) == SYN_PACKET, "synthetic only")
    claim(BASE/"consumed", pin, nonce, sha(parts[TARGET+"/rgb.png"]))
    run = BASE/"runs"/nonce
    cap = run/"capture"
    save(parts, cap)
    site, sw, cfg = worker._setup()
    serial = SYN_SERIAL if mode == "synthetic" else cfg["cameras"][0]["serial"]
    info, _ = batch(cap, pin, serial, mode, fresh=False)
    if mode == "site":
        views = site._verify_session(cap, pin, cfg, archive=False)[:1]
    else:
        views = [sw.read_view(cap, info, TARGET, np.eye(4))]
    need(len(views) == 1 and views[0].frame_id == TARGET, "first only")
    rows, masks = worker._infer(sw, views, run, np.array(info["color"]["K"]))
    need(len(rows) == 1 and "pyrealsense2" not in sys.modules and "mujoco" not in sys.modules, "scope")
    shared = dict(**SAFE, protocol=WIRE, nonce=nonce, session_sha256=pin, mode=mode,
                  input_sha256=sha(body), frame=TARGET)
    raw = encode(dict(**shared, model=sw.MODEL, prompt_sha256=sha(sw.PROMPT.encode()), frames=rows))
    reply = pack({"result.json": raw, **masks})
    (run/"result.json").write_bytes(raw)
    receipt = run/"receipt.json"
    receipt.write_bytes(encode(dict(**shared, reply_sha256=sha(reply), result_sha256=sha(raw),
        code=rows[0]["gate"]["code"], elapsed_ns=rows[0]["elapsed_ns"], attempts=1)))
    return sha(reply).encode()+reply, receipt


def _serve(mode: str, pin: str) -> None:
    need(sys.flags.isolated and __debug__ and Path.cwd() == ROOT and os.getenv("ALLOW_MOTION") == "0", "guard")
    need(pin != ARCHIVE and len(pin) == 64 and bytes.fromhex(pin).hex() == pin
         and (pin == SYN_PIN) == (mode == "synthetic"), "mode/pin")
    need(not (BASE/"consumed"/("session-"+pin)).exists(), "already consumed")
    uid = pwd.getpwnam(os.environ.get("SPARK_SSH_USER", "<SPARK_SSH_USER>")).pw_uid
    deadline = time.monotonic()+SOCKET_TTL
    receipt = None
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(ADDRESS)
        sock.listen(1)
        logging.warning("READY one %s uid-checked batch, no TCP", mode)
        while time.monotonic() < deadline:
            sock.settimeout(max(.1, deadline-time.monotonic()))
            conn, _ = sock.accept()
            with conn:
                _, peer, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if peer != uid:
                    continue
                conn.settimeout(60)
                with conn.makefile("rb") as reader:
                    data = reader.read(LIMIT+162)
                if receipt is not None:
                    need(data == b"R"+receipt.parent.name.encode(), "receipt request")
                    conn.sendall(receipt.read_bytes())
                    logging.warning("RECEIPT %s %s", receipt.parent.name, sha(receipt.read_bytes()))
                    return
                if data == b"B":
                    conn.sendall((BASE/"client.bundle").read_bytes())
                elif data == b"F" and mode == "synthetic":
                    payload = (BASE/"fixture.zip").read_bytes()
                    need(sha(payload) == SYN_PACKET, "fixture")
                    conn.sendall(payload)
                else:
                    need(data[:1] == (b"T" if mode == "synthetic" else b"S"), "opcode")
                    reply, receipt = _process(data[1:], mode, pin)
                    conn.sendall(reply)
                    logging.warning("FINISH %s", receipt.parent.name)
                    deadline = time.monotonic()+120


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    option = p.add_mutually_exclusive_group()
    option.add_argument("--synthetic", action="store_true")
    option.add_argument("--site-pin")
    option.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.synthetic:
        _serve("synthetic", SYN_PIN)
    elif a.site_pin:
        need(sys.stdin.isatty() and input("已获本批静态数据处理许可，输入 OBSERVE " + a.site_pin[:12] + " ") ==
             "OBSERVE "+a.site_pin[:12], "no static approval")
        _serve("site", a.site_pin)
    else:
        logging.warning("dry-run refuse_live=true network=0 motion_write_count=0")
