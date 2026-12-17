"""Tests for the local MuJoCo kitchens. Needs setup_local.sh (skips if FloorPlan10 is missing):
python tests/test_mujoco_sim.py"""

import math
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.mujoco_sim import MujocoController, scenes_dir


def test_no_simulator_depth_reaches_the_robot(c):
    assert c.last_event.depth_frame is None
    assert "depth" not in str(list(c.last_event.metadata)).lower()


def test_vision_brain_refuses_simulator_depth(c):
    import agent
    try:
        agent.run_episode(c, NS(brain="poi", depth="thor"))
    except SystemExit:
        return
    raise AssertionError("GPT must never be given simulator depth")


def test_turning_and_moving_match_thor_conventions(c):
    c.reset()
    c.yaw = 0.0
    assert c.step("RotateRight", degrees=90).metadata["agent"]["rotation"]["y"] == 90
    for yaw, (dx, dz) in {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}.items():
        c.yaw, x, z = float(yaw), c.x, c.z
        if c.step("MoveAhead", moveMagnitude=0.1).metadata["lastActionSuccess"]:
            assert abs(c.x - x - 0.1 * dx) < 1e-6 and abs(c.z - z - 0.1 * dz) < 1e-6
            c.x, c.z = x, z


def test_cannot_drive_through_things(c):
    c.reset()
    blocked = 0
    for yaw in range(0, 360, 45):
        c.reset()
        c.yaw = float(yaw)
        for _ in range(60):
            ok = c.step("MoveAhead").metadata["lastActionSuccess"]
            assert c._clear(c.x, c.z)
            if not ok:
                blocked += 1
                break
    assert blocked == 8                              # 15 m in any direction must hit something


def _open_floor(c, ahead=1.6):
    """A spot with `ahead` m of open floor towards +z, 0.4 m wide on either side."""
    free = c._free_cells()
    n = round(ahead / 0.1)
    return next((i * 0.1, j * 0.1) for i, j in sorted(free)
                if all((i + a, j + k) in free for k in range(n + 1) for a in (-4, 0, 4)))


def test_floor_sensors_see_a_potato_and_an_egg_but_not_the_floor(c):
    from robot.mapping import OccupancyGrid
    from robot.sensors import Pose
    c.layout = None
    c.reset("FloorPlan10")
    x, z = _open_floor(c)
    empty = OccupancyGrid()
    empty.origin = (x, z)
    c.reset(start=(x, z, 0.0))
    empty.add_low(Pose(x, z, 0.0, 1.576), c.floor_ranges())
    ahead = [empty.world_to_cell(x + s, z + f) for f in (0.4, 0.6, 0.8, 1.0) for s in (-0.2, 0.0, 0.2)]
    assert not any(empty.low[gz, gx] > 0 for gx, gz in ahead)        # bare floor is no obstacle
    for kind, f in (("Potato", 0.7), ("Egg", 1.0)):
        o = next(o for o in c.objects if o["type"] == kind)
        c.layout = None
        c.reset("FloorPlan10")
        assert c._change({"id": o["id"], "x": x + 0.15, "z": z + f}) == "done"
        c.reset(start=(x, z, 0.0))
        g = OccupancyGrid()
        g.origin = (x, z)
        g.add_low(Pose(x, z, 0.0, 1.576), c.floor_ranges())
        gx, gz = g.world_to_cell(x + 0.15, z + f)
        assert (g.low[gz - 2:gz + 3, gx - 2:gx + 3] > 0).any(), f"the floor sensors miss a {kind} {f} m ahead"
        assert g.prob()[gz - 2:gz + 3, gx - 2:gx + 3].max() > 0.65
    c.layout = None
    c.reset("FloorPlan10")


def test_bumper_stops_at_a_potato_and_says_where(c):
    o = next(o for o in c.objects if o["type"] == "Potato")
    c.layout = None
    c.reset("FloorPlan10")
    x, z = _open_floor(c)
    assert c._change({"id": o["id"], "x": x - 0.1, "z": z + 0.6}) == "done"     # (6 cm high: under the old 8 cm)
    c.reset(start=(x, z, 0.0))
    e = c.step("MoveAhead", moveMagnitude=0.25)
    assert e.metadata["lastActionSuccess"] and e.metadata["bumper"] is None
    e = c.step("MoveAhead", moveMagnitude=0.25)
    assert not e.metadata["lastActionSuccess"] and e.metadata["bumper"] == "left"
    assert 0.25 < c.z - z < 0.5                       # it went as far as the contact, not all or nothing
    c.layout = None
    c.reset("FloorPlan10")


def test_objects_are_reachable_and_become_visible(c):
    c.reset()
    for kind in ("Fridge", "Bread", "CoffeeMachine"):
        o = next(o for o in c.objects if o["type"] == kind)
        end = c.step("GetShortestPathToObject", objectId=o["id"]).metadata["actionReturn"]["corners"][-1]
        c.x, c.z = end["x"], end["z"]
        c.yaw = math.degrees(math.atan2(o["pos"][0] - c.x, o["pos"][1] - c.z)) % 360
        seen = next(x for x in c.step("Pass").metadata["objects"] if x["objectId"] == o["id"])
        assert seen["visible"] and seen["distance"] < 1.5, kind
        c.yaw = (c.yaw + 180) % 360
        away = next(x for x in c.step("Pass").metadata["objects"] if x["objectId"] == o["id"])
        assert not away["visible"], kind


def _vision_agent(c, policy):
    """The real agent on the real sim; scripted model, exact depth."""
    import numpy as np
    from robot.brain import VisionAgent, VisionBrain
    from robot.controller import Follower
    from robot.depth import DepthSource
    from robot.mapping import OccupancyGrid
    from robot.memory import ObjectMemory
    from robot.planner import Planner
    from robot.runner import Recorder
    from robot.sensors import ThorSensorSource
    from test_brain import FakeClient

    class Exact(DepthSource):                         # tests only: never used with a real model
        def depth(self, event):
            return c.camera.true_depth(*c._axes()).astype(np.float32)

    sensor, grid, rec = ThorSensorSource(c, depth_source=Exact()), OccupancyGrid(), Recorder()
    client = FakeClient(policy)
    return VisionAgent(c, sensor, grid, Follower(c, sensor, grid, Planner(grid), recorder=rec),
                       ObjectMemory(), VisionBrain(model="m", client=client), "Mug", rec,
                       log=lambda *_: None, identify_only=False), client


def _mug_xy(c):
    """Centre of the mug in the current (whole) picture, 0..1, from the simulator."""
    import numpy as np
    o = next(o for o in c.objects if o["type"] == "Mug")
    eye, f, u = c._axes()
    v = o["pos"] - eye
    return 0.5 + (v @ np.cross(f, u)) / (v @ f) / 2, 0.5 - (v @ u) / (v @ f) / 2


def _near_the_mug(c, turned=0.0):
    c.reset()
    mug = next(o for o in c.objects if o["type"] == "Mug")["pos"]
    c.x, c.z = [p for p in c._path_to(mug) if 1.3 < math.dist(p, mug[:2]) < 2.6][-1]
    c.yaw = (math.degrees(math.atan2(mug[0] - c.x, mug[1] - c.z)) + turned) % 360
    c.step("Pass")


def test_closeup_is_the_same_picture_only_sharper(c):
    """The off-axis close-up must line up with a plain crop, or every box in it is misplaced."""
    import numpy as np
    from PIL import Image
    _near_the_mug(c, turned=-20)
    n = c.last_event.frame.shape[0]
    win = (0.5, 0.5, 0.75, 0.75)
    crop = c.last_event.frame[n // 2:3 * n // 4, n // 2:3 * n // 4].astype(float)
    sharp = np.asarray(Image.fromarray(c.zoom_image(win)).resize((n // 4, n // 4), Image.BOX), float)
    other = np.asarray(Image.fromarray(c.zoom_image((0.45, 0.5, 0.7, 0.75))).resize((n // 4, n // 4)), float)
    err, shifted = np.abs(sharp - crop).mean(), np.abs(other - crop).mean()
    assert err < 8 and err < shifted / 2, (err, shifted)


def test_the_robot_gets_pictures_from_real_cameras(c):
    """Lens, sensor and processing (robot/camera_model.py): not the renderer's perfect picture, and a zoom past the
    sensor's pixels has no more detail than they hold."""
    import cv2
    import numpy as np
    _near_the_mug(c)
    win = (0.47, 0.47, 0.53, 0.53)                    # 6 % of the picture: 156 sensor pixels shown on 160
    real, zoom = c.step("Pass").frame, c.zoom_image(win)
    c.camera_effects = False
    try:
        clean, clean_zoom = c.step("Pass").frame, c.zoom_image(win)
    finally:
        c.camera_effects = True
    assert np.abs(real.astype(float) - clean).mean() > 2
    detail = lambda p: cv2.Laplacian(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    assert detail(zoom) < detail(clean_zoom), (detail(zoom), detail(clean_zoom))


def test_search_looks_down_when_not_seen_at_eye_height(c):
    """A mug on the floor 0.9 m ahead is below the level picture: not seen there, the robot looks again with its head
    tilted down, finds it, and identifies it with the head still down."""
    import numpy as np
    from robot.controller import Follower
    from robot.depth import DepthSource
    from robot.mapping import OccupancyGrid
    from robot.memory import ObjectMemory
    from robot.planner import Planner
    from robot.poi import PoiAgent, PoiBrain
    from robot.runner import Recorder
    from robot.sensors import ThorSensorSource
    from test_brain import FakeClient
    mug = next(o for o in c.objects if o["type"] == "Mug")
    c.layout = None
    c.reset("FloorPlan10")
    x, z = _open_floor(c)
    assert c._change({"id": mug["id"], "x": x, "z": z + 0.9}) == "done"
    c.reset(start=(x, z, 0.0))
    p = next(o for o in c.objects if o["id"] == mug["id"])["pos"]

    def where(pose):                                  # the mug in a picture taken from `pose`, 0..1, or None
        a, q = math.radians(pose.yaw_deg), math.radians(pose.pitch_deg)
        f = np.array([math.sin(a) * math.cos(q), math.cos(a) * math.cos(q), -math.sin(q)])
        u = np.array([math.sin(a) * math.sin(q), math.cos(a) * math.sin(q), math.cos(q)])
        v = p - np.array([pose.x, pose.z, pose.cam_height])
        if v @ f <= 0.1:
            return None
        px, py = 0.5 + (v @ np.cross(f, u)) / (v @ f) / 2, 0.5 - (v @ u) / (v @ f) / 2
        return (px, py) if 0.05 < px < 0.95 and 0.05 < py < 0.95 else None

    class Exact(DepthSource):                         # tests only: never used with a real model
        def depth(self, event):
            return c.camera.true_depth(*c._axes()).astype(np.float32)
    box = {}

    def policy(req):
        for i, v in enumerate(box["a"].views):
            at = where(v.frame.pose) if v.closeup is None else None
            if at:
                return {"scene": "s", "target": {"view": i, "box": [at[0] - .03, at[1] - .03, at[0] + .03, at[1] + .03]},
                        "points": [], "pins": [], "surfaces": []}
        return {"scene": "s", "target": None, "points": [], "pins": [], "surfaces": []}
    sensor, grid, rec = ThorSensorSource(c, depth_source=Exact()), OccupancyGrid(), Recorder()
    tilts = []
    sensor_read = sensor.read
    sensor.read = lambda *a: (tilts.append(c.horizon), sensor_read(*a))[1]
    a = PoiAgent(c, sensor, grid, Follower(c, sensor, grid, Planner(grid), recorder=rec), ObjectMemory(),
                 PoiBrain(model="m", client=FakeClient(policy)), "Mug", rec, log=lambda *_: None)
    box["a"] = a
    res = a.run(4)
    assert res["claimed"] and a.calls == 2, (res, a.calls)        # level look, then the look down
    assert max(tilts) >= 35 and math.dist(a.claim["xz"], p[:2]) < 0.25, (max(tilts), a.claim)
    c.layout = None
    c.reset("FloorPlan10")


def test_zoom_shows_what_was_pointed_at(c):
    from test_brain import _reply
    for turn_away in (0, 90):                         # still facing it / it was an earlier picture
        _near_the_mug(c, turned=-20)
        a, _ = _vision_agent(c, lambda req: _reply())
        a._look()
        point = list(_mug_xy(c))
        if turn_away:
            c.step("RotateRight", degrees=turn_away)
        assert a._zoom(_reply(action="zoom", view=0, point=point, zoom=4)).startswith("close-up")
        (x0, y0, x1, y1), (x, y) = a.views[-1].window, _mug_xy(c)
        assert x0 < x < x1 and y0 < y < y1, (turn_away, (x, y), a.views[-1].window)
        back = a.views[-1].whole([(x - x0) / (x1 - x0), (y - y0) / (y1 - y0)])
        assert abs(back[0] - x) < 1e-6 and abs(back[1] - y) < 1e-6


def test_confirmed_but_far_target_is_approached_and_kept_in_view(c):
    """Regression: real GPT found the mug 1.6 m away; the robot looked away and lost it."""
    from test_brain import _reply
    _near_the_mug(c)
    seen = []

    def policy(req):
        x, y = _mug_xy(c)
        seen.append((x, y))
        if len(seen) == 1:
            return _reply(action="turn", degrees=90)  # (the opening sweep left it facing right)
        return _reply(target={"view": 0, "box": [x - .03, y - .03, x + .03, y + .03]}, action="done")
    a, _ = _vision_agent(c, policy)
    c.yaw = (c.yaw + 180) % 360
    a.REACH_M = 0.1
    a.run(3)
    assert "IS the target" in a.trace[1]["result"], a.trace[1]["result"]
    assert 0.3 < seen[2][0] < 0.7, seen               # still looking at it after driving


def test_a_cup_counts_as_a_mug(c):
    from agent import _judge
    c.reset()
    cup = next(o for o in c.objects if o["type"] == "Cup")["pos"]
    c.x, c.z = c._path_to(cup)[-1]
    c.x -= 0.3
    c.yaw = math.degrees(math.atan2(cup[0] - c.x, cup[1] - c.z)) % 360
    c.step("Pass")
    r = {"claimed": True, "reason": "reached"}
    _judge(r, c, "Mug")
    assert r["success"] and not r["exact"]
    _judge(r, c, "Bread")
    assert not r["success"]


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: no local kitchen (run ./setup_local.sh)")
        sys.exit(0)
    ctrl = MujocoController("FloorPlan10", 160, 160)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(ctrl)
    ctrl.stop()
    print("OK: all MuJoCo simulator tests pass")
