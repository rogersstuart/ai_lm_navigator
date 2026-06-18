"""Unit tests for the Stage-4 pure pieces: object memory, frontier detection, pixel->world.
Pure numpy/stdlib (no GPU, THOR, or OpenAI):  python tests/test_perception.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.geometry import pixel_to_world
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.perception import Detection
from robot.sensors import Intrinsics, Pose


def test_memory_remembers_and_finds():
    m = ObjectMemory()
    m.update([Detection("Fridge", (1.0, 2.0), 2.0, 10.0),
              Detection("Mug", (0.0, 0.8), 0.8, 0.0)], 0)
    assert m.find("Mug") == (0.0, 0.8)
    assert m.visible_target("Mug")            # 0.8 m < reach
    assert not m.visible_target("Fridge")     # 2.0 m > reach
    m.update([Detection("Fridge", (1.0, 2.0), 2.0, 10.0)], 1)   # Mug no longer in view
    assert not m.visible_target("Mug")
    assert m.find("Mug") == (0.0, 0.8)        # but still remembered
    assert "Fridge" in m.summary() and "Mug" in m.summary()


def test_pixel_to_world_straight_ahead():
    intr = Intrinsics.from_fov(100, 100, 90.0)
    pose = Pose(x=0.0, z=0.0, yaw_deg=0.0, cam_height=1.5, pitch_deg=0.0)
    wx, wy, wz = pixel_to_world(50, 50, 2.0, pose, intr)   # image centre, 2 m
    assert abs(wx) < 1e-6 and abs(wy - 1.5) < 1e-6 and abs(wz - 2.0) < 1e-6


def test_frontier_found_at_edge_of_explored():
    g = OccupancyGrid(size_m=2.0, res_m=0.1)   # n = 20
    g.origin = (0.0, 0.0)
    g.log[8:12, 8:12] = -2.0                   # a free pocket inside unknown space
    fr = g.nearest_frontier((0.0, 0.0))
    assert fr is not None and len(fr) == 2

    g2 = OccupancyGrid(size_m=2.0, res_m=0.1)
    g2.origin = (0.0, 0.0)                      # all unknown -> nothing to explore
    assert g2.nearest_frontier((0.0, 0.0)) is None


if __name__ == "__main__":
    test_memory_remembers_and_finds()
    test_pixel_to_world_straight_ahead()
    test_frontier_found_at_edge_of_explored()
    print("OK: all perception/memory/frontier tests pass")
