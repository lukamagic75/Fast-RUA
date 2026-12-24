"""Synthetic D435i shapes and timing, with no camera module loaded."""
from __future__ import annotations

from contextlib import nullcontext, redirect_stderr
import io
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any
import unittest
from unittest.mock import Mock, patch

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from offline_support import BLOCKED, R, np


class Camera:
    """Provide in-memory color and depth frames and count waits."""

    def __init__(self, bgr: tuple[int,int,int] = (18,66,120), *, mismatch: bool = False) -> None:
        self.rgb_in = np.empty((480,640,3),dtype=np.uint8)
        self.rgb_in[:,:,:] = bgr
        self.depth_in = np.full((480,640),311,dtype=np.uint16)
        intr = NS(fx=600., fy=602., ppx=320., ppy=240., coeffs=[0.]*5)
        color = NS(get_data=lambda:self.rgb_in,
                   profile=NS(as_video_stream_profile=lambda:NS(get_intrinsics=lambda:intr)))
        depth = NS(get_data=lambda:self.depth_in,get_frame_number=lambda:42)
        raw = NS(get_frame_number=lambda:43 if mismatch else 42)
        pair = NS(get_depth_frame=lambda:raw)
        aligned = NS(get_color_frame=lambda:color,get_depth_frame=lambda:depth)
        self.camera = NS(get_info=lambda x: "Mock D435i" if x=="name" else "mock",
                         first_depth_sensor=lambda:NS(get_depth_scale=lambda:.001))
        self.settings = NS(enable_device=Mock(),enable_stream=Mock())
        self.pipe = NS(start=Mock(return_value=NS(get_device=lambda:self.camera)),
                       wait_for_frames=Mock(return_value=pair),stop=Mock())
        self.rs = NS(camera_info=NS(name="name",serial_number="sn"),
                     context=lambda:NS(query_devices=lambda:[self.camera]),
                     stream=NS(color=0,depth=1),format=NS(bgr8="BGR",z16="Z16"),
                     pipeline=lambda:self.pipe,config=lambda:self.settings,
                     align=lambda mode:NS(process=lambda _:aligned))
        self.v = NS(v=NS(color_lock=nullcontext,camera_id=Mock()),close=Mock(return_value=True),
                    dp=NS(delta=Mock(return_value=.0)), DIR=Path("never-written"), remote=Mock())
        self.s = NS(arm=NS(require_idle=Mock(return_value=dict(joint=[0.]*6,tcp=[0.]*6))),
                    check=Mock(), vision=self.v)
        self.saved = Mock()

    def capture(self, argv: list[str]) -> tuple[Any,...]:
        """Run the candidate acquisition function with recorded in-memory calls."""
        self.s.warmup_frames = R._options(argv).warmup_frames
        with patch.dict(sys.modules, {"pyrealsense2":self.rs}), patch.object(np,"save",self.saved):
            return R._capture(self.s,self.v)


class FrameTests(unittest.TestCase):
    """Exercise warmup control, photometry, stream checks and camera cleanup."""

    def test_default_lower_bound_and_legacy(self) -> None:
        """Count warmup frames separately from two synchronization frames."""
        for argv, warm in (([],15),(["--warmup-frames","8"],8),(["--legacy-path"],30),
                           (["--legacy-path","--warmup-frames","19"],19)):
            c = Camera()
            rgb,z,k,obs,stamp = c.capture(argv)
            self.assertEqual(c.pipe.wait_for_frames.call_count,warm+2)
            self.assertEqual(c.s.arm.require_idle.call_count,2)
            c.pipe.stop.assert_called_once()
            c.saved.assert_called_once()
            self.assertEqual(rgb[0,0].tolist(),[120,66,18])
            self.assertAlmostEqual(z[0,0],.311)
            self.assertEqual(k[1,1],602.)
            self.assertIsNotNone(obs)
            self.assertGreater(stamp,0.)

    def test_invalid_warmup(self) -> None:
        """Reject non-integer and short values before any setup."""
        for token in ("7","0","-1","8.5","nan",""):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                R._options(["--warmup-frames",token])

    def test_darkness_before_remote(self) -> None:
        """One bright patch cannot authorize an otherwise dark image."""
        for gray in (0,2,10):
            c = Camera((gray,)*3)
            c.rgb_in[:24,:24,:] = 255
            with self.assertRaisesRegex(RuntimeError,"过暗"):
                c.capture([])
            c.pipe.stop.assert_called_once()
            c.saved.assert_not_called()
            c.v.remote.assert_not_called()
        Camera((11,11,11)).capture(["--warmup-frames","8"])

    def test_pair_mismatch_rejected(self) -> None:
        """A wrong depth frame cannot reach saving or the vision stage."""
        c = Camera(mismatch=True)
        with self.assertRaisesRegex(RuntimeError,"同帧"):
            c.capture([])
        c.pipe.stop.assert_called_once()
        c.saved.assert_not_called()

    def test_stationarity_rejected(self) -> None:
        """Keep the original threshold on movement during the observation."""
        c = Camera()
        c.v.dp.delta.return_value = .05001
        with self.assertRaisesRegex(RuntimeError,"位姿变化"):
            c.capture([])
        c.pipe.stop.assert_called_once()
        c.saved.assert_not_called()

    def test_warmup_cancel_cleanup(self) -> None:
        """Stop on the first reported fault and close the pipeline."""
        c = Camera()
        c.s.check.side_effect = [None,KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            c.capture([])
        self.assertEqual(c.pipe.wait_for_frames.call_count,1)
        c.pipe.stop.assert_called_once()
        self.assertFalse(BLOCKED)


if __name__=="__main__":
    unittest.main(verbosity=2)
