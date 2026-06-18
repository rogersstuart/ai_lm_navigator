"""Unit test for the occupancy grid's inverse sensor model (robot/mapping.py). Pure numpy:
    python tests/test_mapping.py   (or: pytest tests/)

Synthetic scene: a flat wall 2 m straight ahead (constant depth), camera at yaw=0/pitch=0.
Checks that the cell at the wall becomes OCCUPIED (after corroboration) and the cell halfway
there becomes FREE (ray-traced), while a single observation does NOT yet declare a wall.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from robot.mapping import OccupancyGrid
from robot.sensors import Frame, Intrinsics, Pose

N, FOV, WALL = 100, 90.0, 2.0


def _wall_frame() -> Frame:
    intr = Intrinsics.from_fov(N, N, FOV)
    depth = np.full((N, N), WALL, np.float32)        # constant depth = flat wall 2 m ahead
    pose = Pose(x=0.0, z=0.0, yaw_deg=0.0, cam_height=1.5, pitch_deg=0.0)
    return Frame(rgb=np.zeros((N, N, 3), np.uint8), depth=depth, pose=pose, intr=intr)


def test_wall_occupied_after_corroboration():
    g = OccupancyGrid()
    f = _wall_frame()
    g.update(f)
    p1 = g.prob()
    wx, wz = 0.0, WALL
    gx, gz = g.world_to_cell(wx, wz)
    assert p1[gz, gx] <= 0.65, "one observation should NOT yet be a confirmed wall"
    g.update(f)                                       # a second corroborating view
    assert g.prob()[gz, gx] > 0.65, "wall should be occupied after corroboration"


def test_space_in_front_is_freed():
    g = OccupancyGrid()
    f = _wall_frame()
    g.update(f); g.update(f)
    gx, gz = g.world_to_cell(0.0, WALL / 2.0)         # halfway to the wall
    assert g.prob()[gz, gx] < 0.35, "ray-traced free space in front of the wall"


def test_behind_agent_stays_unknown():
    g = OccupancyGrid()
    f = _wall_frame()
    g.update(f); g.update(f)
    gx, gz = g.world_to_cell(0.0, -1.0)               # behind the camera, never observed
    assert abs(g.prob()[gz, gx] - 0.5) < 0.05, "unobserved cells stay unknown (~0.5)"


if __name__ == "__main__":
    test_wall_occupied_after_corroboration()
    test_space_in_front_is_freed()
    test_behind_agent_stays_unknown()
    print("OK: all mapping tests pass")
