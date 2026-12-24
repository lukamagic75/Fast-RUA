"""T005 单批次 RUA1 接收端。仅在 Spark 运行，原目录只读，不连接设备。"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path
import pwd
import re
import socket
import struct
import subprocess
import sys
import time
from types import ModuleType

ROOT = Path(os.environ.get("FAST_RUA_ROOT", "."))
CODE = ROOT / ".scratch/t004_final_1217/rua"
LIVE = ROOT / ".scratch/t005_live_1220"
MANIFEST = "05875434305d2fadc84c772aef7a3ddd2c76929b22e287556db7142d9af9928a"
SOCKET_NAME = b"\0t004.rua.final.1217"
WAIT_S = 2400
RECEIPT_S = 120
READ_S = 60


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load() -> ModuleType:
    _check(sys.flags.isolated and sys.dont_write_bytecode and __debug__
           and os.getenv("ALLOW_MOTION") == "0" and Path.cwd() == ROOT
           and sys.platform == "linux", "Spark -I -B ALLOW_MOTION=0")
    _check(LIVE.resolve() == LIVE and Path(__file__).resolve().parent == LIVE
           and LIVE.stat().st_uid == os.getuid() and not LIVE.stat().st_mode & 0o022, "T005 root")
    _check(_digest((CODE / "DEPLOY_SHA256.txt").read_bytes()) == MANIFEST, "manifest")
    subprocess.run(["sha256sum", "--quiet", "-c", "DEPLOY_SHA256.txt"], cwd=CODE,
                   check=True, timeout=20)
    sys.path.insert(0, str(CODE))
    import spark_once as engine
    _check(Path(engine.__file__).resolve() == CODE / "spark_once.py"
           and engine.ADDRESS == SOCKET_NAME
           and _digest((engine.OLD / "worker.py").read_bytes()) == engine.WORKER_PIN, "worker")
    # 仅本进程的批次输出路径改变，已封存的代码、运行目录和去重账本均不写入。
    engine.BASE = LIVE
    import worker
    _check(Path(worker.__file__).resolve() == engine.OLD / "worker.py", "worker path")
    worker._setup()
    return engine


def _request(data: bytes, engine: ModuleType) -> tuple[str, str]:
    _check(161 < len(data) <= engine.LIMIT + 161 and data[:1] == b"S", "site only")
    nonce, pin = data[1:33].decode("ascii"), data[33:97].decode("ascii")
    _check(bool(re.fullmatch("[0-9a-f]{32}", nonce))
           and bool(re.fullmatch("[0-9a-f]{64}", pin))
           and pin not in (engine.SYN_PIN, engine.ARCHIVE), "batch")
    _check(data[97:161] == _digest(data[161:]).encode("ascii"), "payload")
    for base in (CODE, LIVE):
        for key in ("session-" + pin, "nonce-" + nonce):
            _check(not (base / "consumed" / key).exists(), "already consumed")
    return nonce, pin


def _serve(engine: ModuleType, uid: int) -> None:
    receipt: bytes | None = None
    nonce = ""
    until = time.monotonic() + WAIT_S
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(SOCKET_NAME)
        server.listen(1)
        logging.info("T005 READY single RUA1 site batch, TTL %d s", WAIT_S)
        while time.monotonic() < until:
            server.settimeout(max(0.01, until - time.monotonic()))
            conn, _ = server.accept()
            with conn:
                peer = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]
                if peer != uid:
                    continue
                conn.settimeout(READ_S)
                with conn.makefile("rb") as reader:
                    data = reader.read(engine.LIMIT + 162 if receipt is None else 34)
                if not data:
                    continue
                if receipt is not None:
                    _check(data == b"R" + nonce.encode("ascii"), "receipt identity")
                    conn.sendall(receipt)
                    logging.info("T005 receipt sent, closing")
                    return
                nonce, pin = _request(data, engine)
                response, path = engine._process(data[1:], "site", pin)
                _check(path.resolve() == LIVE / "runs" / nonce / "receipt.json", "receipt path")
                receipt = path.read_bytes()
                conn.sendall(response)
                until = time.monotonic() + RECEIPT_S
        raise TimeoutError("T005 single batch expired")


def main() -> None:
    """核验依赖并在显式指定 --once 时接收一批 Windows 直接提交的现场图像。"""
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    opt = argparse.ArgumentParser(allow_abbrev=False)
    opt.add_argument("--once", action="store_true")
    args = opt.parse_args()
    engine = _load()
    uid = pwd.getpwnam(os.environ.get("SPARK_SSH_USER", "<SPARK_SSH_USER>")).pw_uid
    logging.info("T005 verified, motion=0, camera=0")
    if args.once:
        _serve(engine, uid)


if __name__ == "__main__":
    main()
