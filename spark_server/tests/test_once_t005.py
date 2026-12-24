"""无硬件与网络的 T005 接收端测试。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import t005_once as app


class TestOnce(unittest.TestCase):
    """固定协议边界，验证失败时不会重复推理。"""

    def setUp(self) -> None:
        """建立全新的 T005 专用输出目录。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for key in ("CODE", "LIVE"):
            obj = patch.object(app, key, self.root / key)
            obj.start()
            self.addCleanup(obj.stop)
        self.engine = ModuleType("unit")
        self.engine.LIMIT = 1024
        self.engine.SYN_PIN = "c" * 64
        self.engine.ARCHIVE = "d" * 64
        self.nonce = b"f" * 32
        self.wire = b"S" + self.nonce + b"a" * 64 + hashlib.sha256(b"payload").hexdigest().encode() + b"payload"
        receipt = app.LIVE / "runs" / self.nonce.decode() / "receipt.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_bytes(b"receipt")
        self.engine._process = MagicMock(return_value=(b"reply", receipt))

    def test_reject(self) -> None:
        """拒绝非现场、篡改和重复请求。"""
        for wire in (b"", b"T" + self.wire[1:], self.wire[:-1], self.wire + bytes(1025),
                     self.wire.replace(b"a" * 64, b"c" * 64), self.wire.replace(b"a" * 64, b"d" * 64),
                     self.wire.replace(self.nonce, b"." * 32)):
            with self.assertRaises(ValueError):
                app._request(wire, self.engine)
        p = app.CODE / "consumed" / ("nonce-" + self.nonce.decode())
        p.parent.mkdir(parents=True)
        p.touch()
        with self.assertRaises(ValueError):
            app._request(self.wire, self.engine)
        self.engine._process.assert_not_called()

    def _stream(self, msg: bytes, uid: int) -> MagicMock:
        peer = MagicMock()
        peer.__enter__.return_value = peer
        peer.getsockopt.return_value = struct.pack("3i", 1, uid, 8)
        peer.makefile.return_value.__enter__.return_value.read.return_value = msg
        return peer

    def _serve(self, last: bytes) -> tuple[MagicMock, MagicMock]:
        wrong = self._stream(self.wire, 6)
        first = self._stream(self.wire, 5)
        second = self._stream(last, 5)
        with patch.object(app, "socket", SimpleNamespace(socket=MagicMock(), AF_UNIX=1, SOCK_STREAM=1,
                                                        SOL_SOCKET=1, SO_PEERCRED=17)):
            server = app.socket.socket.return_value.__enter__.return_value
            server.accept.side_effect = [(wrong, None), (first, None), (second, None)]
            app._serve(self.engine, 5)
        wrong.makefile.assert_not_called()
        return first, second

    def test_single(self) -> None:
        """模拟直连及单独的 R 回执。"""
        first, second = self._serve(b"R" + self.nonce)
        self.engine._process.assert_called_once_with(self.wire[1:], "site", "a" * 64)
        first.sendall.assert_called_once_with(b"reply")
        second.sendall.assert_called_once_with(b"receipt")

    def test_repeated(self) -> None:
        """第二个 S 消息不触发第二次推理。"""
        with self.assertRaises(ValueError):
            self._serve(self.wire)
        self.engine._process.assert_called_once()
