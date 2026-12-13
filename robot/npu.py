"""The depth model on the laptop's NPU (Snapdragon X): the same network and weights as on the CPU, about
seven times faster, and it leaves the CPU free. Set up once with `python tools/setup_npu.py`; without
that, or with NAV_NPU=0, everything runs on the CPU as before.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

SIDE = 518
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"      # the one setup_npu.py converts
_shared = None


def home() -> Path:
    """Folder on the Windows side (a link made by setup_npu.py)."""
    return Path("~/.cache/ai_lm_navigator/npu").expanduser()


def available() -> bool:
    return os.getenv("NAV_NPU", "1") != "0" and (home() / "depth518.ctx.onnx").exists()


def windows_path(p) -> str:
    return subprocess.run(["wslpath", "-w", str(Path(p).resolve())], capture_output=True, text=True,
                          check=True).stdout.strip()


class NpuDepth:
    """The helper process. `depth(rgb)`: (518, 518, 3) uint8 -> (518, 518) metres, unscaled."""

    def __init__(self) -> None:
        worker = Path(__file__).resolve().parent.parent / "tools" / "npu_worker.py"
        self._p = subprocess.Popen([str(home() / "py" / "python.exe"), windows_path(worker), windows_path(home())],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._lock = threading.Lock()
        atexit.register(self._p.kill)
        if self._p.stdout.readline() != b"ready\n":
            raise RuntimeError("the NPU helper did not start")

    def depth(self, rgb) -> np.ndarray:
        assert rgb.shape == (SIDE, SIDE, 3) and rgb.dtype == np.uint8
        with self._lock:
            self._p.stdin.write(np.ascontiguousarray(rgb).data)
            self._p.stdin.flush()
            raw = self._p.stdout.read(SIDE * SIDE * 2)
        if len(raw) != SIDE * SIDE * 2:
            self._p.kill()
            self._p.wait()
            raise RuntimeError("the NPU helper stopped")
        return np.frombuffer(raw, np.float16).astype(np.float32).reshape(SIDE, SIDE)


def shared() -> NpuDepth:
    """One helper for the whole program: starting it takes a few seconds."""
    global _shared
    if _shared is None or _shared._p.poll() is not None:
        _shared = NpuDepth()
    return _shared
