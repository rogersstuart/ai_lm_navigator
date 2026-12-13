"""The depth model on the NPU must give what it gives on the CPU, only faster. Skips without
tools/setup_npu.py:  python tests/test_npu.py"""

import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot import npu
from robot.depth import NeuralDepth
from robot.mujoco_sim import MujocoController, scenes_dir


def test_same_depth_but_faster():
    c = MujocoController("FloorPlan10", 640, 640)
    fast, slow, off, took = NeuralDepth(scale=1.0), NeuralDepth(scale=1.0, device=-1), [], {"npu": [], "cpu": []}
    for k in range(9):
        e = c.step("RotateRight", degrees=45) if k else c.last_event
        out = []
        for name, d in (("npu", fast), ("cpu", slow)):
            t = time.time()
            out.append(d.depth(NS(frame=e.frame, metadata=e.metadata)))
            took[name].append(time.time() - t)
        assert out[0].shape == out[1].shape == (640, 640)
        off.append(np.abs(out[0] - out[1]) / out[1])
    c.stop()
    ms = {k: np.median(v[1:]) * 1000 for k, v in took.items()}
    print(f"     npu {ms['npu']:.0f} ms, cpu {ms['cpu']:.0f} ms; difference: typical {np.median(off):.2%}, "
          f"99% within {np.percentile(off, 99):.2%}")
    assert np.median(off) < 0.02 and np.percentile(off, 99) < 0.06 and ms["npu"] < ms["cpu"] / 2


def test_falls_back_to_the_cpu_when_the_helper_dies():
    def dead():
        raise RuntimeError("test")
    real, npu.shared = npu.shared, dead
    try:
        d = NeuralDepth(scale=1.0)
        assert "pipeline" in type(d._ensure()).__name__.lower()
    finally:
        npu.shared = real


def test_carries_on_when_the_helper_dies_halfway():
    frame = np.random.default_rng(0).integers(0, 255, (640, 640, 3), np.uint8)
    d = NeuralDepth(scale=1.0)
    before = d.depth(NS(frame=frame, metadata={}))
    npu.shared()._p.kill()
    npu.shared()._p.wait()
    after = d.depth(NS(frame=frame, metadata={}))     # (a new event: not the remembered depth)
    assert np.abs(before - after).max() < 0.01


if __name__ == "__main__":
    if not npu.available() or not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: NPU not set up (python tools/setup_npu.py)")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("  ok:", name)
    print("OK: all NPU tests pass")
