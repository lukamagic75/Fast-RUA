"""Run the portable original test bodies without any archived-evidence substitution.

The Windows suite eagerly reads acquisition logs before creating its test class.
This entry point loads its original definitions and binds only verified constants
and Mock helpers, leaving the historical tests for a separate, explicit ledger.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from typing import Any
import unittest
from unittest.mock import Mock, patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_support import (B, B_FILE, BLOCKED, CFG, FIELD, KEYS, R, ROOT, SEALED_SHA,
                             Rotation, archive_source, binary_fill_holes, checked, cv2, label, np)

LOG = logging.getLogger("mac_regression")
# Explicitly separate every test that needs an unavailable Windows artifact.
HISTORICAL = {
    "test_reference":"16:54 P1 run.log",
    "test_recorded_depth":"16:54 P1 run.log, mask.png, aligned_z16.npy",
    "test_return_isolated":"poses/20261220_152243_26ad2345.json",
    "test_p3_retraction":"19:30 P3 log, mask, depth, offline_capture_replay.json",
    "test_real_top_history":"17:48/17:51/19:14/19:30 log + capture series",
    "test_place_both_directions_1mm":"assembly_readonly.jsonl",
    "test_lift":"17:32 hand_trace.jsonl",
    "test_actual_p2_preview_1912":"19:12 P2 log, review, mask and depth",
    "test_current_after_recenter":"19:14 P2 log, review, mask, depth and revised_fk_ik_readonly.jsonl",
    "test_p4_image_crosscheck":"17:51 and 19:14 P4 logs and review images",
    "test_mask_1845_rejected":"18:45 P2 mask and review",
    "test_real_place_replay":"19:02 and 19:43 controller FK/IK traces and archived AGV pose",
    "test_p2_interpolation":"p2_joint_line_readonly.jsonl and field pi05_live/bridge",
}
OLD_ORDER = frozenset(("test_sequences","test_real_q_targets"))


def _portable() -> tuple[type[unittest.TestCase], dict[str, Any]]:
    source = archive_source("tests/offline_rua_1222.py")
    assert source == (ROOT / "tests/offline_rua_1222.py").read_bytes()
    entry = next(node for node in ast.parse(source).body if isinstance(node,ast.If))
    # Reuse the test class, actual synthetic fixtures and the original FK reference.
    names = {"ref","rt","P","held","empty"}
    funcs = {"vector","replay","sim_offset","configured","surface"}
    parts = [node for node in entry.body if
             (isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
              and node.targets[0].id in names)
             or (isinstance(node,ast.FunctionDef) and node.name in funcs)
             or (isinstance(node,ast.ClassDef) and node.name=="Sim")]
    ref = next(x for x in parts if isinstance(x,ast.Assign) and x.targets[0].id=="ref")
    keyboard = NS(kbhit=Mock(), getwch=Mock())
    # These are source aliases for Mac, never an override of the runtime _pinned check.
    state = dict(globals(), __name__="original_1950_mac", root=ROOT, path=ROOT/"no_capture",
                 d=vars(R), m=NS(**vars(R)), cfg=json.loads(checked(FIELD)), keys=KEYS,
                 b=NS(ACTION_SEQUENCE=KEYS, RECENTER=B.RECENTER, pose_matrix=B.pose_matrix),
                 msvcrt=keyboard, taught=ast.literal_eval(ref.value)["fk"])
    checked(B_FILE)
    code = compile(ast.Module(parts, type_ignores=[]),"<verified-original-test-bodies>","exec")
    exec(code, state)
    # The original test passes NumPy arrays from its fake _surface. Preserve
    # its own vector fixture, while test_lite uses the actual B.vector.
    state["b"].vector = state["vector"]
    suite = state["Sim"]
    tests = set(unittest.defaultTestLoader.getTestCaseNames(suite))
    assert len(tests)==40 and set(HISTORICAL)<tests and OLD_ORDER<tests
    return suite, state


def _run_cases() -> None:
    cls, state = _portable()
    def original_order(args: list[str]) -> Any:
        return R._options(["--legacy-path", *args])
    names = unittest.defaultTestLoader.getTestCaseNames(cls)
    for legacy in (False,True):
        selected = [n for n in names if n not in HISTORICAL and (n in OLD_ORDER)==legacy]
        LOG.info("Original bodies %d, %s",len(selected),"--legacy-path" if legacy else "default CLI")
        with patch.dict(sys.modules, {"msvcrt":state["msvcrt"]}), \
             patch.object(state["m"],"_options",original_order if legacy else R._options):
            result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(cls(n) for n in selected))
        assert result.testsRun==len(selected) and result.wasSuccessful() and not result.skipped
    LOG.info("27 original bodies passed. Optional 16:2x alarm log scan unavailable; injected 0x601 cases ran.")
    LOG.info("13 original historical replays lack local evidence; distinct Mock scenarios in test_equivalents.py")
    for method, dependency in HISTORICAL.items():
        LOG.info("ORIGINAL_EVIDENCE_MISSING %s  %s",method,dependency)


def _run_review() -> None:
    # The unedited review suite needs lib/recipe.json relative to its own path.
    test = archive_source("tests/offline_review_p2.py")
    assert test == (ROOT/"tests/offline_review_p2.py").read_bytes()
    runner = (ROOT/"run_rua_p1_p4.py").read_bytes()
    reviewer = (ROOT/"review_p2.py").read_bytes()
    expected = archive_source("review_p2.py").replace(SEALED_SHA.encode(),
                                                       hashlib.sha256(runner).hexdigest().encode())
    assert expected == reviewer
    with tempfile.TemporaryDirectory(prefix="review-") as scratch:
        home = Path(scratch).resolve()
        (home/"lib").mkdir()
        (home/"tests").mkdir()
        source = home/"tests/offline_review_p2.py"
        for file, raw in ((source,test), (home/"run_rua_p1_p4.py",runner),
                          (home/"review_p2.py",reviewer), (home/"lib/recipe.json",checked(FIELD))):
            file.write_bytes(raw)
        env = dict(__file__=str(source),__name__="original_review")
        LOG.info("Executing authenticated offline_review_p2.py unchanged against the candidate pair")
        exec(compile(test, str(source), "exec"), env)
        result = env["result"]
        assert result.testsRun == 10 and result.wasSuccessful() and not result.skipped


def main() -> None:
    """Run 37 original cases; the other 13 require separate archive evidence."""
    if not __debug__:
        raise RuntimeError("Assertions are required")
    _run_cases()
    _run_review()
    assert not BLOCKED
    LOG.info("37/37 portable original test bodies passed, no network or driver operations")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(message)s")
    logging.getLogger("rua").setLevel(logging.CRITICAL)
    main()
