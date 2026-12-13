"""The grabbing subsystem: one box in, real contact physics, no language or depth model.
Needs setup_local.sh:  python tests/test_grasp.py"""

import inspect
import math
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

import robot.grasp
from robot.controller import Follower
from robot.depth import DepthSource
from robot.grasp import Grabber
from robot.mapping import OccupancyGrid
from robot.mujoco_sim import MujocoController, scenes_dir
from robot.planner import Planner
from robot.runner import Recorder
from robot.sensors import ThorSensorSource
from robot.track import intersect


def _setup(c, kind="Mug", away=1.8, start=0):
    """Robot `away` metres from the object, facing it, map of the surroundings in place."""
    c.reset()
    o = next(o for o in c.objects if o["type"] == kind)
    path = c._path_to(o["pos"])
    c.x, c.z = [p for p in path if math.dist(p, o["pos"][:2]) < away][0]
    c.yaw = math.degrees(math.atan2(o["pos"][0] - c.x, o["pos"][1] - c.z)) % 360
    c.step("Pass")

    class Exact(DepthSource):                         # only builds the driving map, as a test fixture
        def depth(self, event):
            return c.camera.true_depth(*c._axes()).astype(np.float32)
    sensor, grid, rec = ThorSensorSource(c, depth_source=Exact()), OccupancyGrid(), Recorder()
    follower = Follower(c, sensor, grid, Planner(grid), recorder=rec)
    for _ in range(4):
        rec.step(c, "RotateRight", degrees=90)
        for _ in range(2):
            grid.update(sensor.read())
    return Grabber(c, sensor, follower, rec, log=lambda *_: None), o


def _box(c, o):
    """The object's true box in the fixed camera's picture: what a perfect GPT would answer."""
    eye, f, u = c._axes()
    v = o["points"] - eye
    x, y = .5 + (v @ np.cross(f, u)) / (v @ f) / 2, .5 - (v @ u) / (v @ f) / 2
    return [x.min(), y.min(), x.max(), y.max()]


def test_rays_meet():
    p = np.array([.1, .5, .9])
    rays = [(o, (p - o) / np.linalg.norm(p - o)) for o in map(np.array, ([0, 0, 1.4], [0, 0, 1.1]))]
    q, err = intersect(rays)
    assert np.allclose(p, q) and err < 1e-9


def test_gpt_has_no_part_in_grabbing():
    """User's design: GPT gives one box; the subsystem decides everything else."""
    src = inspect.getsource(robot.grasp) + inspect.getsource(robot.track)
    assert "brain" not in src and "openai" not in src.lower() and "chat" not in src


def test_one_box_gives_the_position(c):
    g, o = _setup(c)
    assert g.lock(_box(c, o))
    assert np.linalg.norm(g.target.p - o["pos"]) < 0.06, (g.target.p, o["pos"])


def test_a_wrong_match_cannot_move_the_target(c):
    """It must not jump to something else: a match far from the known spot is refused."""
    g, o = _setup(c)
    assert g.lock(_box(c, o))
    known = g.target.p.copy()
    g.target.p = known + [0.35, 0, 0]                 # pretend we expect it 35 cm away from where it is
    moved = g.target.p.copy()
    g._follow(search=0.5)
    assert np.linalg.norm(g.target.p - moved) <= g.target.slack + 1e-6


def test_picks_up_the_mug(c):
    g, o = _setup(c)
    before = o["pos"][2]
    got = g.grab(_box(c, o))
    assert got["grasped"] and c.held({"Mug"}) and not c.held({"Bread"}), got
    assert o["pos"][2] > before + 0.1
    c.reset()                                         # and a reset puts it back
    assert abs(o["pos"][2] - before) < 0.005 and not c.held({"Mug"})


def test_closing_on_nothing_is_noticed(c):
    g, o = _setup(c, away=0.9)
    assert g.lock(_box(c, o))
    g.target.p = g.target.p + [0, 0, 0.14]            # above the mug: thin air
    assert not g._take() and not c.held({"Mug"})


if __name__ == "__main__":
    test_rays_meet()
    test_gpt_has_no_part_in_grabbing()
    if not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: no local kitchen (run ./setup_local.sh)")
        sys.exit(0)
    ctrl = MujocoController("FloorPlan10", 320, 320)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and fn.__code__.co_argcount:
            fn(ctrl)
    ctrl.stop()
    print("OK: all grasping tests pass")
