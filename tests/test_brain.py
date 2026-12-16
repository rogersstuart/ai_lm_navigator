"""End-to-end test of the vision brain in a tiny fake house (ray-cast depth) with a scripted model.
No GPU, THOR, or OpenAI (needs numpy + pillow):  python tests/test_brain.py"""

import json
import math
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.brain import ACTIONS, SCHEMA, VisionAgent, VisionBrain
from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.planner import Planner
from robot.runner import Recorder
from robot.sensors import Pose, ThorSensorSource
from robot.topdown import render_topdown

PX = 120
FRIDGE = (2.7, 2.7)                                   # centre of its near face is ~(2.4, 2.4)
# Axis-aligned full-height blocks (x0, z0, x1, z1): outer walls, a divider, the fridge behind it.
BLOCKS = [(-3.2, -3.2, -3, 3.2), (3, -3.2, 3.2, 3.2), (-3.2, -3.2, 3.2, -3), (-3.2, 3, 3.2, 3.2),
          (0.9, 0.0, 1.1, 3.0), (2.4, 2.4, 3.0, 3.0)]


def _cast(x, z, dx, dz):
    """Distance along (dx, dz) to the nearest block (vectorised slab test)."""
    best = np.full(dx.shape, 1e9)
    with np.errstate(divide="ignore", invalid="ignore"):
        for x0, z0, x1, z1 in BLOCKS:
            ax, bx = (x0 - x) / dx, (x1 - x) / dx
            az, bz = (z0 - z) / dz, (z1 - z) / dz
            near = np.maximum(np.minimum(ax, bx), np.minimum(az, bz))
            far = np.minimum(np.maximum(ax, bx), np.maximum(az, bz))
            best = np.where((near <= far) & (near > 1e-6), np.minimum(best, near), best)
    return best


class FakeThor:
    def __init__(self):
        self.x, self.z, self.yaw = -1.0, 1.5, 0.0
        self._event(True)

    def step(self, action, degrees=30.0, moveMagnitude=0.25, **_):
        ok = True
        if action.startswith("Rotate"):
            self.yaw = (self.yaw + (degrees if action == "RotateRight" else -degrees)) % 360
        elif action.startswith("Move"):
            s = moveMagnitude if action == "MoveAhead" else -moveMagnitude
            nx = self.x + s * math.sin(math.radians(self.yaw))
            nz = self.z + s * math.cos(math.radians(self.yaw))
            ok = not any(x0 - .15 < nx < x1 + .15 and z0 - .15 < nz < z1 + .15
                         for x0, z0, x1, z1 in BLOCKS)
            if ok:
                self.x, self.z = nx, nz
        return self._event(ok)

    def _event(self, ok):
        f = PX / 2
        us, vs = np.meshgrid(np.arange(PX), np.arange(PX))
        xc, yc = (us - f) / f, (vs - f) / f
        st, ct = math.sin(math.radians(self.yaw)), math.cos(math.radians(self.yaw))
        d = _cast(self.x, self.z, st + xc * ct, ct - xc * st)
        with np.errstate(divide="ignore"):
            d = np.where(yc > 0, np.minimum(d, 1.576 / np.maximum(yc, 1e-9)), d)
        self.last_event = NS(frame=np.zeros((PX, PX, 3), np.uint8), depth_frame=d, metadata={
            "fov": 90.0, "lastActionSuccess": ok, "objects": [],
            "agent": {"position": {"x": self.x, "z": self.z}, "rotation": {"y": self.yaw},
                      "cameraHorizon": 0.0}})
        return self.last_event

    def fridge_box(self, yaw):
        """Where the fridge appears for a camera at `yaw`, or None if hidden / out of frame."""
        dx, dz = FRIDGE[0] - self.x, FRIDGE[1] - self.z
        st, ct = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
        fwd, right = dx * st + dz * ct, dx * ct - dz * st
        if fwd < 0.2 or abs(right) >= fwd * 0.95:
            return None
        d = math.hypot(dx, dz)
        if _cast(self.x, self.z, np.array([dx / d]), np.array([dz / d]))[0] < d - 0.6:
            return None                               # something stands in front of it
        u = 0.5 + right / fwd / 2
        return [u - .03, .4, u + .03, .55]


def _reply(**kw):
    base = dict(target=None, objects=[], surfaces=[], reasoning="r", action="look_around", view=None,
                point=None, degrees=None, meters=None, object=None, frontier=None, notes="n")
    return {**base, **kw}


class FakeClient:
    """Stands in for OpenAI: calls policy(request) -> reply dict, and records every request."""

    def __init__(self, policy):
        self.requests, self.policy = [], policy
        self.looks, self.identify = 0, {"shape": "", "what": "the target", "is_target": True}
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **req):
        if req["response_format"]["json_schema"]["name"] == "identify":
            self.looks += 1
            return NS(choices=[NS(message=NS(content=json.dumps(self.identify)))])
        self.requests.append(req)
        return NS(choices=[NS(message=NS(content=json.dumps(self.policy(req))))])


def _agent(policy):
    c = FakeThor()
    sensor, grid, memory = ThorSensorSource(c), OccupancyGrid(), ObjectMemory()
    rec = Recorder()
    follower = Follower(c, sensor, grid, Planner(grid), recorder=rec)
    client = FakeClient(policy)
    a = VisionAgent(c, sensor, grid, follower, memory, VisionBrain(model="m", client=client), "Fridge",
                    rec, log=lambda *_: None, identify_only=False)
    return c, a, client


def test_finds_hidden_target_end_to_end():
    """Target is behind a divider: the robot must drive round, see it, approach, and stop."""
    box = {}

    def policy(req):
        c, a = box["c"], box["a"]
        for i, v in enumerate(a.views):
            b = c.fridge_box(v.frame.pose.yaw_deg)
            if b:
                t = {"view": i, "box": b}
                if math.dist((c.x, c.z), (2.4, 2.4)) < 1.3 and i == len(a.views) - 1:
                    return _reply(target=t, action="done")
                return _reply(target=t, action="go_to", view=i, point=[(b[0] + b[2]) / 2, b[3]])
        if a.frontiers:                               # head for the far side of the divider
            n = min(range(len(a.frontiers)), key=lambda k: math.dist(a.frontiers[k], (2.0, -1.0)))
            return _reply(action="explore", frontier=n + 1)
        return _reply()

    c, a, client = _agent(policy)
    box.update(c=c, a=a)
    res = a.run(30)
    assert res["claimed"] and res["reason"] == "reached", res
    assert math.dist((c.x, c.z), (2.4, 2.4)) < 1.5 and c.x > 1.1, (c.x, c.z)
    assert a.recorder.path_len > 3.0                  # really drove around the divider


def test_frames_and_map_are_sent_every_decision():
    _, a, client = _agent(lambda req: _reply(action="turn", degrees=45))
    a.run(3)
    counts = []
    for req in client.requests:
        parts = req["messages"][1]["content"]
        counts.append(sum(p["type"] == "image_url" for p in parts))
        assert all(p["image_url"]["url"].startswith("data:image/jpeg;base64,")
                   for p in parts if p["type"] == "image_url")
    assert counts == [4, 2, 2]                        # sweep: 3 views + map; then 1 view + map


def test_done_is_checked_and_bad_input_is_survivable():
    replies = iter([_reply(action="done"), _reply(action="go_to", view=9, point=[.5, .5]),
                    _reply(action="go_to", view=0, point=None), _reply(action="explore", frontier=99),
                    _reply(action="go_to_object", object="Sofa"),
                    _reply(target={"view": 7, "box": [1]}, action="turn"),
                    _reply(objects=[{"label": "Sink", "view": 0, "box": ["a"]}], action="give_up"),
                    _reply(action="give_up")])
    _, a, _ = _agent(lambda req: next(replies))
    res = a.run(20)
    assert res == {"claimed": False, "steps": 8, "reason": "gave_up"}
    assert a.trace[0]["result"].startswith("rejected")
    assert all(t["result"].startswith("invalid") for t in a.trace[1:6])


def test_lookalike_is_rejected_by_the_second_look():
    """Regression: real GPT declared a white vase to be the mug and the run ended as a success."""
    def policy(req):
        n = len(client.requests)
        return _reply(target={"view": 0, "box": [.4, .6, .6, .9]}, action="done") if n in (2, 3) \
            else _reply(action="turn", degrees=180) if n == 1 else _reply(action="give_up")
    _, a, client = _agent(policy)
    client.identify = {"shape": "narrow neck", "what": "a vase", "is_target": False}
    a.REACH_M = 99
    res = a.run(8)
    assert not res["claimed"] and client.looks == 2
    assert "vase" in a.trace[1]["result"] and a.memory.find("Fridge") is None
    sent = client.requests[2]["messages"][1]["content"][0]["text"]
    assert "CORRECTION" in sent and "vase" in sent    # GPT is told, so it can look elsewhere


def test_api_failure_is_loud():
    def boom(req):
        raise ConnectionError("no network")
    _, a, _ = _agent(boom)
    try:
        a.run(5)
    except ConnectionError:
        return
    raise AssertionError("an API failure must not be hidden")


def test_mirror_does_not_open_free_space():
    mirror = [{"kind": "mirror", "view": 0, "box": [0.3, 0.0, 0.7, 1.0]}]
    free = []
    for surfaces in ([], mirror):
        _, a, _ = _agent(lambda req: _reply(surfaces=surfaces, action="turn", degrees=5))
        for i in range(4):                            # several frames of evidence to call a cell free
            a._look()
            a._observe_and_decide(i, 4)
        free.append(int((a.grid.prob() < a.grid.free_thr).sum()))
    assert 0 < free[1] < free[0], free


def test_explore_goals_are_away_from_the_robot():
    _, a, _ = _agent(lambda req: _reply())
    for _ in range(12):
        a.c.step("RotateRight")
        a.grid.update(a.sensor.read())
    goals = [xz for xz, _ in a.grid.frontier_clusters(min_size=10)]
    assert goals and all(math.dist(xz, (-1.0, 1.5)) > 0.6 for xz in goals)


def test_follower_gets_round_a_corner():
    """Regression: skipping the near corner waypoint drove into the divider's end until stuck (6
    bumps). A single touch is fine: it is remembered and planned around."""
    c, a, _ = _agent(lambda req: _reply())
    c.x, c.z = 1.4, 0.2                               # just past the divider; goal on its far side
    c._event(True)
    bumps, real = [], c.step
    def step(**kw):
        e = real(**kw)
        bumps.append(not e.metadata["lastActionSuccess"])
        return e
    c.step = step
    for _ in range(12):
        step(action="RotateRight")
        a.grid.update(a.sensor.read())
    res = a.follower.goto((-0.5, 1.0), max_actions=60, log=False, arrive_m=0.35)
    assert res["status"] == "arrived" and sum(bumps) <= 2, (res, sum(bumps))


def test_odometry_counts_motion_before_the_first_read():
    """Regression: the opening left turn was dropped, leaving the pose 90 deg wrong all episode."""
    from robot.runner import make_localizer
    c = FakeThor()
    sensor = ThorSensorSource(c, localizer=make_localizer(c, True))
    c.step("RotateLeft", degrees=90)
    err = (sensor.read().pose.yaw_deg - c.yaw + 180) % 360 - 180
    assert abs(err) < 12, err


def test_topdown_is_heading_up():
    g = OccupancyGrid()
    g.origin = (0.0, 0.0)
    gx, gz = g.world_to_cell(1.5, 0.0)                # a wall due +x of the robot
    g.log[gz - 4:gz + 5, gx - 4:gx + 5] = 5.0
    for yaw, (row, col) in {90.0: (0, 1), 0.0: (1, 2), 180.0: (1, 0), 270.0: (2, 1)}.items():
        img = render_topdown(g, Pose(0, 0, yaw, 1.5), size=300)
        black = np.argwhere((img == 0).all(axis=2))
        r, c = black.mean(axis=0)
        assert (int(r // 100), int(c // 100)) == (row, col), (yaw, r, c)


def test_schema_is_strict():
    def walk(s):
        if s.get("type") == "object":
            assert s["additionalProperties"] is False and s["required"] == list(s["properties"])
            for p in s["properties"].values():
                walk(p)
        for sub in s.get("anyOf", []) + ([s["items"]] if "items" in s else []):
            walk(sub)
    walk(SCHEMA)
    assert SCHEMA["properties"]["action"]["enum"] == list(ACTIONS)


def test_gpt_checks_what_the_hand_holds():
    """After a grab GPT gets the hand camera's picture (and the head's, if any) and says if it is the target."""
    client = FakeClient(lambda req: {"shape": "tall, narrow", "what": "a pepper shaker", "is_target": False})
    pic = np.zeros((64, 64, 3), np.uint8)
    r = VisionBrain(model="m", client=client).in_hand("SaltShaker", [pic, pic])
    content = client.requests[-1]["messages"][0]["content"]
    assert r["is_target"] is False and sum(c["type"] == "image_url" for c in content) == 2
    assert "PHOTO 2" in content[0]["text"] and client.requests[-1]["response_format"]["json_schema"]["strict"]


def test_gpt_boxes_the_target_close_up():
    """It gets the picture it chose the target in as well, and is asked for that same thing."""
    answer = {"marked": "a mug", "seen": "a mug from above", "box": [0.4, 0.3, 0.6, 0.7]}
    client, pic = FakeClient(lambda req: answer), np.zeros((64, 64, 3), np.uint8)
    brain = VisionBrain(model="m", client=client)
    assert brain.find_close("Mug", pic, pic)["box"] == [0.4, 0.3, 0.6, 0.7]
    req = client.requests[-1]
    assert req["response_format"]["json_schema"]["strict"]
    assert sum(c["type"] == "image_url" for c in req["messages"][0]["content"]) == 2
    answer["box"] = None
    assert brain.find_close("Mug", pic, pic)["box"] is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK: all vision-brain tests pass")
