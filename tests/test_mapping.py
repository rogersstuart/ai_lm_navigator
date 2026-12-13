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


def test_blurred_edges_are_dropped_but_slanted_walls_are_kept():
    """Regression: depth blurred between a counter edge and the floor behind it walled off aisles."""
    from robot.mapping import _smeared
    u = np.arange(640)
    wall = np.broadcast_to(0.3 * 320 / np.maximum(u - 320 + 0.5, 1), (640, 640))[:, 360:]   # 0.3 m to the side
    assert _smeared(np.array(wall)).mean() < 0.01
    edge = np.broadcast_to(1.0 + 1.5 / (1 + np.exp(-(u - 320) / 3.0)), (640, 640)).copy()   # 1.0 -> 2.5 m
    bad = _smeared(edge)[300]
    blurred = (edge[300] > 1.15) & (edge[300] < 2.3)
    assert bad[blurred].all() and bad.sum() < 60


def test_looking_over_a_chair_does_not_erase_it():
    """Regression: rays to the far floor pass over low obstacles and used to mark them free."""
    g = OccupancyGrid()
    pose, intr = Pose(0, 0, 0, 1.576), Intrinsics.from_fov(160, 160, 90.0)
    v = (np.arange(160)[:, None] + 0.0 - intr.cy) / intr.fy
    floor = np.where(v > 0.05, 1.576 / np.maximum(v, 1e-3), 9.0)
    g.update(Frame(rgb=None, depth=np.broadcast_to(floor, (160, 160)).copy(), pose=pose, intr=intr))
    g.mark_bump(pose, reach_m=1.0)                    # 1 m ahead: below the bottom of the picture
    gx, gz = g.world_to_cell(0.0, 1.0)
    for _ in range(20):
        g.update(Frame(rgb=None, depth=np.broadcast_to(floor, (160, 160)).copy(), pose=pose, intr=intr))
    assert g.prob()[gz, gx] > g.occ_thr


if __name__ == "__main__":
    test_blurred_edges_are_dropped_but_slanted_walls_are_kept()
    test_looking_over_a_chair_does_not_erase_it()
    test_wall_occupied_after_corroboration()
    test_space_in_front_is_freed()
    test_behind_agent_stays_unknown()
    print("OK: all mapping tests pass")
