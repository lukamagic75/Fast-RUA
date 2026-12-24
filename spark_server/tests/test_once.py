"""Regression tests with a synthetic model response. No transfer, site module or SDK."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from check_rua import PROMPT
from contract import MASK, SYN_PIN, SYN_SERIAL, TARGET, WIRE, batch, claim, save, verify
from fixture import CENTER, build
from legacy import SYNTH, geometry, mock_pair
from packet import FILES, SAFE, encode, pack, sha, unpack
from rua_demo import execute
from vision import evaluate


class TestOnce(unittest.TestCase):
    """Test the new one-shot path independently of 008 or 006."""

    @classmethod
    def setUpClass(cls) -> None:
        """Read the fixed payload to avoid platform-dependent PNG encoders."""
        path = Path(__file__).with_name("fixture.zip")
        cls.body = path.read_bytes() if path.exists() else build()[0]

    def setUp(self) -> None:
        """Create a new ledger and a deterministic V2 oracle for each test."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parts = unpack(self.body, FILES)
        self.info = json.loads(self.parts["session.json"])
        self.calls: list[bytes] = []
        self.confirmations: list[str] = []
        self.point = list(CENTER)
        self.corrupt = False

    def _transport(self, msg: bytes) -> bytes:
        self.calls.append(msg[:1])
        if msg == b"F":
            return self.body
        if msg[:1] == b"R":
            self.assertEqual(msg[1:], self.nonce.encode())
            return encode(self.receipt)
        self.assertEqual(msg[:1], b"T")
        self.nonce = msg[1:33].decode()
        self.assertEqual(msg[33:97].decode(), SYN_PIN)
        self.assertEqual(msg[97:161].decode(), sha(msg[161:]))
        self.assertEqual(msg[161:], self.body)
        m = np.zeros((480, 640), np.uint8)
        cv2.rectangle(m, (228, 100), (451, 350), 255, -1)
        png = cv2.imencode(".png", m)[1].tobytes()
        img = cv2.imdecode(np.frombuffer(self.parts[TARGET+"/rgb.png"], np.uint8), 1)
        z = np.load(io.BytesIO(self.parts[TARGET+"/aligned_z16.npy"]), allow_pickle=False)
        g = evaluate(img[:, :, ::-1].copy(), z.astype("f")*.001, np.array(self.info["color"]["K"]),
                     m > 0, self.point)
        row = dict(frame=TARGET, uv=self.point, status="mask_returned", mask_sha256=sha(png), gate=g)
        common = dict(**SAFE, protocol=WIRE, mode="synthetic", nonce=self.nonce, frame=TARGET,
                      session_sha256=SYN_PIN, input_sha256=sha(self.body))
        if self.corrupt:
            g["xyz"][2] += .015
        r = encode(dict(**common, frames=[row], model="Fast-RUA-9B-SFT", prompt_sha256=PROMPT))
        self.reply = pack({"result.json": r, MASK: png})
        self.receipt = dict(**common, code=g["code"], reply_sha256=sha(self.reply), result_sha256=sha(r))
        return sha(self.reply).encode()+self.reply

    def _confirm(self, key: str) -> bool:
        self.confirmations.append(key)
        return True

    def _call(self, name: str = "out") -> dict:
        return execute(self.root/name, None, SYN_PIN, SYN_SERIAL, self._transport, self._confirm,
                       ledger=self.root/"used")

    def test_positive(self) -> None:
        """Confirm one binding, complete one symbolic transfer and stop on repeat."""
        r = self._call()
        self.assertEqual((r["transfers"], r["motion_write_count"], len(self.confirmations)), (1, 0, 1))
        with self.assertRaises(FileExistsError):
            self._call("different-out")
        self.assertEqual(self.calls.count(b"T"), 1)
        self.assertEqual(r["trace"][-1], "RECENTER_2")

    def test_failed_gate(self) -> None:
        """Never select a different frame or ask again when the first point fails."""
        self.point = [0, 0]
        r = self._call()
        self.assertEqual((r["status"], r["transfers"]), ("STOP_OUTSIDE", 0))
        self.assertEqual(self.calls.count(b"T"), 1)
        self.assertFalse(self.confirmations)

    def test_changed_xyz(self) -> None:
        """Recomputing the digests cannot mask a second correction to Z."""
        self.corrupt = True
        with self.assertRaisesRegex(ValueError, "XYZ"):
            self._call()
        self.assertFalse(self.confirmations)

    def test_binding(self) -> None:
        """Reject mismatched server receipts and non-zero write claims."""
        self._call()
        for k, v in dict(nonce="a"*32, frame="frame_01", motion_write_count=1, session_sha256="0"*64,
                         mode="site", reply_sha256="f"*64).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                verify(self.info, self.parts, self.nonce, "synthetic", self.reply, {**self.receipt, k:v})

    def test_invalid_depth(self) -> None:
        """An empty or conflicting center is never replaced with a valid fallback."""
        for kind in ("EMPTY", "CONFLICT"):
            z = np.full((480, 640), .3, dtype=np.float32)
            if kind == "EMPTY":
                z[:] = 0
            else:
                z[:, ::2] = .36
            m = np.zeros_like(z, dtype=bool)
            m[110:370, 210:430] = True
            g = evaluate(np.full((*z.shape, 3), [50, 160, 70], np.uint8), z,
                         np.array(self.info["color"]["K"]), m, [320, 240])
            self.assertIn(kind, g["reasons"])
            with self.assertRaises(ValueError):
                geometry(g, SYNTH)

    def test_profile(self) -> None:
        """Reject changed pin, bad serial, replay under site mode and mutated bytes."""
        cap = self.root/"cap"
        save(self.parts, cap)
        for p, s, m in ((SYN_PIN, "123", "synthetic"), ("a"*64, SYN_SERIAL, "synthetic"),
                        (SYN_PIN, SYN_SERIAL, "site")):
            with self.assertRaises(ValueError):
                batch(cap, p, s, m)
        (cap/TARGET/"raw_z16.npy").write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            batch(cap, SYN_PIN, SYN_SERIAL, "synthetic")

    def test_claim(self) -> None:
        """Charge the nonce and image before transmission even across new sessions."""
        claim(self.root, "a"*64, "b"*32, "c"*64)
        for p, n, rgb in (("a", "d", "e"), ("d", "b", "e"), ("e", "f", "c")):
            with self.assertRaises(FileExistsError):
                claim(self.root, p*64, n*32, rgb*64)

    def test_original_offset(self) -> None:
        """Validate the independently calculated Windows 009 synthetic geometry."""
        g = dict(code="OK", reasons=[], xyz=[.018, -.001, .314])
        pose, off = geometry(g, SYNTH)
        np.testing.assert_allclose(pose[:3, 3], [.018, -.001, .334])
        np.testing.assert_allclose(off, [7.5, -84, 149, 0, 0, 180])
        for extra in (dict(error_offset_mm=[0,0,15]), dict(rotation=-np.eye(3)),
                      dict(units="mm"), dict(center_to_surface_object_m=None)):
            with self.assertRaises(ValueError):
                geometry(g, {**SYNTH, **extra})
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            mock_pair(g, SYNTH, lambda _:False, "x")
        with self.assertRaisesRegex(ValueError, "hand stop"):
            mock_pair(g, SYNTH, self._confirm, "x", grip=False)
        with self.assertRaises(PermissionError):
            mock_pair(g, SYNTH, self._confirm, "x", dry_run=False)
