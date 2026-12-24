"""D027 one inference per batch. The other two images are never fallback choices."""
from __future__ import annotations

import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from check_rua import PROMPT, _batch, _gate
from packet import FILES, FRAMES, SAFE, encode, need, pack, sha, unpack

SYN_PIN = "ef3ec25e0d1c8aa3c0a2ee21dbe1abd68f5b972ed0eb8a721ba36dda5c3b79ac"
SYN_PACKET = "1e8c6ab8af9ddadfbb72f7076a26523ca27db839d9c29ef512c1c2348283d53f"
SYN_SERIAL = "000000000000"
TARGET = FRAMES[0]
MASK = TARGET + "/mask.png"
HERE = Path(__file__).resolve().parent
MAX_SITE_SECONDS = 300
WIRE = "RUA1"
Row = dict[str, Any]


def _safe(o: Row) -> None:
    need(all(type(o[k]) is type(v) and o[k] == v for k, v in SAFE.items()), "unsafe")


def save(parts: dict[str, bytes], root: Path) -> None:
    """Write validated named files into a brand new private directory.

    Args:
        parts: Input or reply files from the bounded packet reader.
        root: New directory.
    """
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, value in parts.items():
        need(name in (*FILES, MASK, "result.json"), "unexpected member")
        path = root / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with path.open("xb") as f:
            f.write(value)
    if "session.json" in parts:
        (root / "session.json.sha256").write_text(sha(parts["session.json"])+"  session.json\n",
                                                 encoding="ascii")


def batch(root: Path, pin: str, serial: str, mode: str, fresh: bool = True) -> tuple[Row, dict[str, bytes]]:
    """Run the original input verifier plus single-attempt profile checks.

    Args:
        root: Input folder.
        pin: Independently supplied digest.
        serial: Approved camera identity or the fixture identifier.
        mode: synthetic or site.
        fresh: Require new capture for site submission. Offline audit may be delayed.

    Returns:
        Session and bytes, with the same three frames used at both ends.
    """
    need(mode in ("synthetic", "site") and (pin == SYN_PIN) == (mode == "synthetic"), "source")
    info, parts = _batch(root, pin, serial)
    need(len({r["sha256"]["rgb.png"] for r in info["frames"]}) == 3, "RGB replay")
    if mode == "synthetic":
        need(serial == SYN_SERIAL and info["source"] == "SYNTHETIC_V1"
             and sha(pack(parts)) == SYN_PACKET, "fixture")
    else:
        need(serial != SYN_SERIAL and "source" not in info and "SYNTH" not in info["name"].upper()
             and info["warmup_frames"] == 30 and info["firmware"] and "T_color_depth" in info, "site")
        if fresh:
            at = datetime.fromisoformat(info["frames"][0]["host_utc"])
            need(0 <= (datetime.now(timezone.utc) - at).total_seconds() < MAX_SITE_SECONDS, "old batch")
    f = info["frames"][0]
    for k in ("raw_z16.npy", "aligned_z16.npy"):
        z = np.load(io.BytesIO(parts[TARGET + "/" + k]), allow_pickle=False)
        need(np.any((z > 0) & (z < 65535)), "invalid depth")
    need(f["raw_depth"]["number"] == f["aligned"]["number"]
         and f["raw_depth"]["domain"] == f["aligned"]["domain"]
         and f["raw_depth"]["timestamp_ms"] == f["aligned"]["timestamp_ms"], "depth clock")
    return info, parts


def claim(ledger: Path, pin: str, nonce: str, first_rgb: str) -> None:
    """Consume the session, first RGB and nonce before inference or transmission.

    Args:
        ledger: Fixed durable directory independent of output and session name.
        pin: Session SHA256.
        nonce: Request identifier.
        first_rgb: First image digest.
    """
    need(re.fullmatch("[a-f0-9]{32}", nonce) and
         all(re.fullmatch("[a-f0-9]{64}", k) for k in (first_rgb, pin)), "identity")
    ledger.mkdir(mode=0o700, parents=True, exist_ok=True)
    for label, key in (("session", pin), ("nonce", nonce), ("rgb", first_rgb)):
        with (ledger / f"{label}-{key}").open("xb") as f:
            f.write(encode(dict(session=pin, nonce=nonce, rgb=first_rgb)))


def verify(info: Row, parts: dict[str, bytes], nonce: str, mode: str,
           reply: bytes, srv: Row, win: Row | None = None) -> Row:
    """Verify a one-frame reply, recomputing V2 directly against the three-frame envelope.

    Args:
        info: Checked session.
        parts: Original bytes.
        nonce: Issued nonce.
        mode: synthetic or site.
        reply: Raw result packet.
        srv: Independent Spark receipt.
        win: Optional Windows receipt for a second audit.

    Returns:
        Verified decision. Rejection is evidence, never a target.
    """
    payload = pack(parts)
    pin = sha(parts["session.json"])
    need(mode in ("synthetic", "site") and (mode == "synthetic") == (pin == SYN_PIN), "mode")
    files = unpack(reply, ("result.json", MASK))
    need(reply == pack(files), "reply format")
    r = json.loads(files["result.json"])
    for item in (srv, r) if win is None else (srv, r, win):
        _safe(item)
        need(item["nonce"] == nonce and item["session_sha256"] == pin
             and item["input_sha256"] == sha(payload) and item["mode"] == mode
             and item["protocol"] == WIRE and item["frame"] == TARGET, "binding")
    need(r["prompt_sha256"] == PROMPT and r["model"] == "Fast-RUA-9B-SFT"
         and len(r["frames"]) == 1, "model/attempt count")
    row, = r["frames"]
    need(row["frame"] == TARGET, "frame")
    gate = row["gate"]
    if row["status"] == "mask_returned":
        _gate(parts, info, row, files[MASK])
        need((gate["code"] == "OK") == (gate["xyz"] is not None), "gate")
    else:
        need(row["status"] in ("no_point", "invalid_point", "sam_error", "sam_empty")
             and row["mask_sha256"] is None and MASK not in files and gate["code"] == "NO_MASK"
             and gate["reasons"] == ["NO_MASK"] and gate["xyz"] is gate["pixel"] is None, "no mask")
    for receipt in (srv,) if win is None else (srv, win):
        need(receipt["reply_sha256"] == sha(reply) and receipt["result_sha256"] == sha(files["result.json"])
             and receipt["code"] == gate["code"], "receipts")
    if win is not None:
        a, b, c, d = win["stage_ns"]
        need(win["platform"] == "win32" and all(type(t) is int for t in (a, b, c, d))
             and 0 < a <= b < c <= d and d - a == win["e2e_ns"] and c - b == win["ssh_ns"]
             and win["request_bytes"] == len(payload) + 161 and win["reply_bytes"] == len(reply) + 64,
             "client timing")
    return gate
