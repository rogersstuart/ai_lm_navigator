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


def test_the_arm_is_out_of_the_way_while_driving(c):
    """Regression: the raised arm filled the main camera's view, so the map had a phantom obstacle."""
    g, _ = _setup(c)
    folded = c.last_event.frame.astype(int)
    c.move_arm(1.5, lift=1.45, reach=0.0)
    assert np.abs(c.last_event.frame - folded).mean() > 3              # up: in the picture ...
    g._stow("walking up")
    assert np.abs(c.last_event.frame - folded).mean() < 0.5            # ... stowed: not


def test_backs_off_when_the_arm_is_blocked(c):
    """Regression: it reached for 84 cm, was stopped at 48, and closed the hand on thin air."""
    for reach, lift, expect in ((0.48, None, "blocked"), (None, 0.07, "landed")):
        g, o = _setup(c, away=0.9)
        assert g.lock(_box(c, o))
        done, real = [], g._arm

        def arm(status=None, **kw):                   # an arm that does not get all the way
            done.append(g.dbg.get("status") if status is None else status)
            at = real(status, **kw)
            if g.dbg["status"] in ("reaching over it", "lowering"):
                at = {**at, "reach": min(at["reach"], reach or 9), "lift": at["lift"] + (lift or 0)}
            return at
        g._arm = arm
        assert g._take() == expect
        assert "closing" not in done and "pulling the arm back" in done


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
    ctrl = MujocoController("FloorPlan10", 640, 640)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and fn.__code__.co_argcount:
            fn(ctrl)
    ctrl.stop()
    print("OK: all grasping tests pass")
