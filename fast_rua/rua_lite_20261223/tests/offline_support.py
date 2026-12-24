"""Mac CPU fixtures for the 19:50 package. No device modules or live I/O."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import zipfile

HOME = Path.home()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAB = Path(os.environ.get("RUA_LAB_ROOT", str(ROOT / "assets")))
SCENE = Path(os.environ.get("MUQ_SCENE_XML", str(LAB / "scene.xml")))
DESKTOP = Path(os.environ.get("FR3C_RECIPE_PATH", str(LAB / "robot_transfer_final.json")))
FIELD = Path(os.environ.get("FR3C_FIELD_RECIPE_PATH", str(LAB / "field_robot_transfer_final.json")))
B_FILE = Path(os.environ.get("FR3C_B_FILE", str(DESKTOP.with_suffix(".py"))))
VIEW_FILE = Path(os.environ.get("RUA_VIEW_CAPTURE_JSON", str(LAB / "capture.json")))
ARCHIVE = Path(os.environ.get("RUA_SEALED_ZIP", str(LAB / "RUA_VERIFIED_20261222_1950.zip")))
VIEW_NAME = "20261220_152243_26ad2345.json"
PINS = {
    ARCHIVE: "932953fc9128e937ca6a93ae11eb3e31b3e84d879d7e2cf93f000a9e09d7f193",
    B_FILE: "ecc034735f7033643a98da1c1d4f6b5dd3177888ba69329c3cbd277b9433ff53",
    SCENE: "73402630e04db5ea35ecd44fe7b5941971f9a2ed1555470f6203bef4913e76bc",
    DESKTOP: "9aeb14864fbb49815285d1f5b66b62caa9f35b7de7142ca2549c54c0d39a691f",
    FIELD: "5d3829cbff71d9f9ee92243587344788da15171b29ec373b5c90b8cc7905d9f6",
    VIEW_FILE: "26f28a0bb8949b83fecf1f36a77b0a7fb5854cd77da5a24f1e5a768882a7772a",
}
SEALED_SHA = "b3db9708e47675cb7d4397d76ef88c88a6be6c5f0458452b3fb873dce5f6a721"
VIEW_SHA = "f8a5513765d952b8165560fe6972213dfb5b578abe4f3cf41529eb64cea7a4b1"
BLOCKED: list[str] = []
RANDOM_SEED = 42
os.environ["MUJOCO_GL"] = "disable"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
_extra_sp = os.environ.get("RUA_EXTRA_SITE_PACKAGES", "")
if _extra_sp:
    sys.path.append(_extra_sp)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    # MuJoCo's native macOS import checks for Rosetta using this local query.
    if event == "subprocess.Popen" and args[:2] == ("sysctl", ["sysctl", "-n", "sysctl.proc_translated"]):
        return
    if event.startswith(("socket.", "os.system", "os.spawn", "os.exec", "os.posix_spawn",
                         "os.add_dll_directory", "os.startfile")) or event == "subprocess.Popen":
        BLOCKED.append(event)
        raise AssertionError(f"Prohibited offline I/O {event}")
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0]).casefold()
        if any(part in name for part in ("holdout", "canfdhand.py", "pyrealsense2", "zlgcan.dll")):
            raise AssertionError("Device or excluded input")


sys.addaudithook(_audit)
import numpy as np
import cv2
import scipy
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.ndimage import binary_fill_holes, label
import mujoco as mj
cv2.setNumThreads(1)


def checked(path: Path) -> bytes:
    """Read one pinned local input and reject a changed digest."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path]:
        raise ValueError(f"Changed input {path.name}")
    return data


def module(name: str, path: Path) -> ModuleType:
    """Load a verified test dependency with its main entry point disabled."""
    spec = importlib.util.spec_from_file_location(name, path)
    if not spec or not spec.loader:
        raise ImportError(name)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def archive_source(name: str) -> bytes:
    """Read an original test or script from the verified ZIP."""
    checked(ARCHIVE)
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest = {n: h for h, n in (line.split("  ", 1) for line in
                    z.read("SHA256SUMS.txt").decode().splitlines())}
        data = z.read(name)
        if hashlib.sha256(data).hexdigest() != manifest[name]:
            raise ValueError(name)
        return data


def observation() -> tuple[list[float], str]:
    """Prefer the original pinned pose, else use the identified same-station capture."""
    exact = ROOT / "poses" / VIEW_NAME
    if exact.exists():
        data = exact.read_bytes()
        if hashlib.sha256(data).hexdigest() != VIEW_SHA:
            raise ValueError("AGV pose hash mismatch")
        return json.loads(data)["jt_cur_pos"], "SEALED_VIEW"
    return CAPTURE["before"]["jt_cur_pos"], "PROXY_20261220_171759"


checked(B_FILE)
B = module("_b_local_math", B_FILE)
R = module("run_rua_p1_p4", ROOT / "run_rua_p1_p4.py")
KEYS = B.ACTION_SEQUENCE
CFG = json.loads(checked(FIELD))
DESIGN = json.loads(checked(DESKTOP))
CAPTURE = json.loads(checked(VIEW_FILE))
for key in ("operation", "observation", "limits", "initial_pose", "motion", "camera_in_tool_m"):
    if CFG[key] != DESIGN[key]:
        raise AssertionError(f"Different recipes for {key}")
if set(sys.modules) & {"Robot", "canfdHand", "pyrealsense2", "dump_pose"}:
    raise AssertionError("Unexpected hardware module")
AGV, VIEW_SOURCE = observation()
VIEWS = {**CFG["observation"], KEYS[0]: AGV, KEYS[2]: R._p2_view(AGV)}
LOG = logging.getLogger("offline")
