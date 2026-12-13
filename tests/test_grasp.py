"""The grabbing subsystem: one box in, real contact physics, no language or depth model.
Needs setup_local.sh:  python tests/test_grasp.py"""

import inspect
import math
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

import robot.clutter
import robot.grasp
from robot.controller import Follower
from robot.depth import DepthSource
from robot.grasp import Grabber
from robot.mapping import OccupancyGrid
from robot.mujoco_sim import MujocoController, scenes_dir
from robot.planner import Planner
from robot.runner import Recorder
from robot.sensors import ThorSensorSource
from robot.track import Shot, Target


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


def test_gpt_has_no_part_in_grabbing():
    """User's design: GPT gives one box; the subsystem decides everything else."""
    src = "".join(map(inspect.getsource, (robot.grasp, robot.track, robot.clutter)))
    assert "brain" not in src and "openai" not in src.lower() and "chat" not in src


def test_one_box_gives_the_position(c):
    g, o = _setup(c)
    assert g.lock(_box(c, o))
    assert np.linalg.norm(g.target.p - o["pos"]) < 0.06, (g.target.p, o["pos"])


def test_the_target_stays_on_its_line_of_sight(c):
    """Whatever later pictures show, it can only be where the box said: somewhere on that line."""
    g, o = _setup(c)
    assert g.lock(_box(c, o))
    line, start = g.target.line.copy(), g.target.ref.pos.copy()
    assert g._measure_again()
    off = g.target.p - start
    assert np.linalg.norm(off - (off @ line) * line) < 1e-9 and np.linalg.norm(g.target.p - o["pos"]) < 0.04


def test_is_not_fooled_by_an_identical_twin(c):
    """Regression: next to the pepper stands an identical salt shaker, and it used to switch over."""
    from robot import drills
    pepper = next(o for o in c.objects if o["type"] == "PepperShaker")
    said = []
    r = drills.grab(c, pepper["id"], (0.3, 0.2), log=said.append)
    assert r["ok"] and abs(r["aims"][-1]["right"]) < 3, (r, said)


def _statue_in_front_of_the_apple(c):
    """(apple, a spot from which the statue stands between robot and apple)"""
    c.reset()
    apple, statue = (next(o for o in c.objects if o["type"] == t) for t in ("Apple", "Statue"))
    away = statue["pos"][:2] - apple["pos"][:2]
    return apple, apple["pos"][:2] + away / np.linalg.norm(away) * 0.75


def test_sees_what_is_in_the_way(c):
    """One look at the table, depth from the depth model: blocked behind the statue, clear elsewhere."""
    from robot.clutter import Clutter
    from robot.depth import NeuralDepth
    apple, behind = _statue_in_front_of_the_apple(c)
    c.x, c.z = -0.6, 1.6
    c.yaw = math.degrees(math.atan2(apple["pos"][0] - c.x, apple["pos"][1] - c.z)) % 360
    c.step("Pass")
    c.move_arm(1.0, lift=1.45, reach=0.0)
    table, net = Clutter(apple["pos"], apple["narrow"], apple["size"][2]), NeuralDepth()
    assert table.add(net.raw(c.last_event.frame), *c._axes())
    pos, fwd, up = c.hand_camera()
    assert table.add(net.raw(c.hand_image()), c.to_world(pos), c.to_world(fwd, False), c.to_world(up, False))
    assert table.in_the_way(behind)
    assert not table.in_the_way(apple["pos"][:2] + [0.0, 0.75])


def test_notices_that_the_arm_is_blocked(c):
    """Regression: it reached for 84 cm, hit the statue at 48, and closed on thin air."""
    g, _ = _setup(c, "Apple")
    apple, behind = _statue_in_front_of_the_apple(c)
    c.x, c.z = map(float, behind)
    c.yaw = math.degrees(math.atan2(apple["pos"][0] - c.x, apple["pos"][1] - c.z)) % 360
    c.step("Pass")
    g.target = Target(Shot.make(c.last_event.frame, *g._head_axes()), [300, 300, 340, 340])
    g.target.p = apple["pos"].copy()
    g.dbg["status"] = ""
    assert g._take() == "blocked"
    assert np.linalg.norm(apple["pos"][:2] - g.target.p[:2]) < 0.15      # and it did not sweep the table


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
    assert g._take() == "missed" and not c.held({"Mug"})


if __name__ == "__main__":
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
