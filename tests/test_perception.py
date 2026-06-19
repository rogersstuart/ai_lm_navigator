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


def test_memory_merges_jittery_detections():
    m = ObjectMemory()
    # the same physical coffee maker, with label + position jitter across frames -> one object
    m.update([Detection("Coffee Maker", (3.00, 1.00), 2.0, 5.0)], 0)
    m.update([Detection("Coffee machine", (3.10, 1.05), 2.0, 5.0)], 1)
    m.update([Detection("coffee maker", (2.95, 0.98), 2.0, 5.0)], 2)
    assert len(m.objects) == 1, "jittery detections of one object should merge"
    # a distinct nearby mug (incompatible label) must NOT merge into the coffee maker
    m.update([Detection("Mug", (3.30, 1.30), 1.0, 0.0)], 3)
    assert len(m.objects) == 2 and m.find("Mug") is not None
    m.forget("Mug")
    assert m.find("Mug") is None and len(m.objects) == 1


def test_target_view_prefers_live_visible():
    m = ObjectMemory()
    for s in range(3):                                   # a far mug seen often (high count)
        m.update([Detection("Mug", (5.0, 5.0), 5.0, 30.0, image_cx=0.1, image_area=0.001)], s)
    m.update([Detection("Mug", (0.0, 1.0), 1.0, 0.0, image_cx=0.55, image_area=0.05)], 3)
    cx, area, vis, dist = m.target_view("Mug")           # must be the LIVE visible one, not max-count
    assert vis and abs(cx - 0.55) < 1e-6 and area == 0.05


def test_frontier_clusters_and_coverage():
    g = OccupancyGrid(size_m=4.0, res_m=0.1)
    g.origin = (0.0, 0.0)
    g.log[15:25, 15:25] = -2.0            # a free block surrounded by unknown
    g.observed[15:25, 15:25] = True
    fc = g.frontier_clusters(min_size=4)
    assert len(fc) >= 1 and fc[0][1] > 10                 # one frontier ring, sizeable
    assert g.coverage() > 0.9                             # the free block is all observed
    g2 = OccupancyGrid(size_m=2.0, res_m=0.1)
    g2.origin = (0.0, 0.0)
    assert g2.frontier_clusters() == []                  # all-unknown -> nothing to explore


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
