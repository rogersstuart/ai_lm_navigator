"""Unit tests for the reflection-robust front-end: depth confidence mask + bearing triangulation.
Pure NumPy -- no GPU / THOR:  python tests/test_reflection.py"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.depth import confidence_mask
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory, _triangulate
from robot.perception import Detection, surface_mask
from robot.sensors import Intrinsics, Pose


def test_mask_rejects_specular_far_keeps_texture():
    rng = np.random.default_rng(0)
    rgb = rng.integers(40, 160, (64, 64, 3)).astype(np.uint8)   # textured, not-too-bright base
    depth = np.full((64, 64), 2.0, np.float32)
    rgb[10:20, 10:20] = 255                                     # specular white patch (C1)
    depth[40:50, 40:50] = 100.0                                 # implausibly far (C4)
    trust = confidence_mask(rgb, depth, max_range=5.0)
    assert not trust[15, 15]          # specular masked out
    assert not trust[45, 45]          # far-depth masked out
    assert trust[30, 30]              # ordinary textured surface kept


def test_triangulate_converges():
    true = (2.0, 2.0)
    rays = [(ox, oz, math.atan2(true[0] - ox, true[1] - oz), 1.0)
            for ox, oz in [(0.0, 0.0), (0.0, 2.0), (2.0, 0.0)]]
    xz, rms, parallax = _triangulate(rays)
    assert abs(xz[0] - 2.0) < 1e-3 and abs(xz[1] - 2.0) < 1e-3
    assert rms < 1e-6 and parallax > 10.0


def test_triangulate_rejects_parallel():
    true = (2.0, 2.0)
    rays = [(ox, 0.0, math.atan2(true[0] - ox, true[1]), 1.0) for ox in (0.0, 0.01, 0.02)]
    out = _triangulate(rays)                       # tiny baseline -> ill-conditioned / low parallax
    assert out is None or out[2] < 10.0


def test_triangulate_flags_outlier_with_residual():
    true = (2.0, 2.0)
    rays = [(ox, oz, math.atan2(true[0] - ox, true[1] - oz), 1.0)
            for ox, oz in [(0.0, 0.0), (0.0, 2.0), (2.0, 0.0)]]
    rays.append((0.0, 0.0, math.atan2(5.0, -3.0), 1.0))        # a wrong-direction (phantom) ray
    _, rms, _ = _triangulate(rays)
    assert rms > 0.2                              # inconsistent ray -> large residual -> untrusted


def test_surface_mask_rasterize():
    m = surface_mask([{"kind": "mirror", "box": [0.0, 0.0, 0.5, 0.5]}], (20, 20))
    assert m.dtype == bool and m[0, 0] and m[9, 9] and not m[19, 19]


def test_surface_wall_inserts_cells():
    g = OccupancyGrid(size_m=8.0, res_m=0.1)
    g.origin = (0.0, 0.0)
    intr = Intrinsics.from_fov(64, 64, 90.0)
    pose = Pose(x=0.0, z=0.0, yaw_deg=0.0, cam_height=1.0, pitch_deg=0.0)
    depth = np.full((64, 64), 2.0, np.float32)            # surrounding real geometry at 2 m
    surf = surface_mask([{"box": [0.3, 0.3, 0.7, 0.7]}], (64, 64))
    cells = g._surface_wall(surf, depth, None, intr, pose)
    assert cells.size > 0                                  # a wall is localized for the mirror


def test_memory_bearing_merge_no_fragment():
    m = ObjectMemory()
    pose = Pose(x=0.0, z=0.0, yaw_deg=0.0, cam_height=1.0, pitch_deg=0.0)
    for d in (2.0, 5.0, 3.5):                              # same chair, scattered DEPTH, same bearing
        m.update([Detection("Chair", (0.0, d), d, 0.0, bearing_world=0.0)], 0, pose)
    assert sum(1 for e in m.objects if e["label"].lower() == "chair") == 1   # one track, not three


def test_memory_prunes_stale_singleton():
    m = ObjectMemory()
    pose = Pose(x=0.0, z=0.0, yaw_deg=0.0, cam_height=1.0, pitch_deg=0.0)
    m.update([Detection("Bottle", (1.0, 1.0), 1.4, 0.0, bearing_world=20.0)], 0, pose)
    assert any(e["label"] == "Bottle" for e in m.objects)
    m.update([], 10, pose)                                 # unseen for 10 > ttl(3) -> pruned
    assert not any(e["label"] == "Bottle" for e in m.objects)


if __name__ == "__main__":
    test_mask_rejects_specular_far_keeps_texture()
    test_triangulate_converges()
    test_triangulate_rejects_parallel()
    test_triangulate_flags_outlier_with_residual()
    test_surface_mask_rasterize()
    test_surface_wall_inserts_cells()
    test_memory_bearing_merge_no_fragment()
    test_memory_prunes_stale_singleton()
    print("OK: all reflection-robustness tests pass")
