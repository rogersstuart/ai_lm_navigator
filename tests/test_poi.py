"""Tests for the points-of-interest search, in the fake room of test_brain.py (no GPU, THOR, OpenAI):
python tests/test_poi.py"""

import math
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.planner import Planner
from robot.poi import SURVEY_SCHEMA, PoiAgent, PoiBrain
from robot.runner import Recorder
from robot.sensors import ThorSensorSource
from test_brain import FakeClient, FakeThor


def _answer(**kw):
    return {**dict(scene="s", target=None, points=[], pins=[], surfaces=[]), **kw}


def _agent(policy):
    c = FakeThor()
    sensor, grid, rec = ThorSensorSource(c), OccupancyGrid(), Recorder()
    client = FakeClient(policy)
    a = PoiAgent(c, sensor, grid, Follower(c, sensor, grid, Planner(grid), recorder=rec), ObjectMemory(),
                 PoiBrain(model="m", client=client), "Fridge", rec, log=lambda *_: None)
    return c, a, client


def _point(what, chance, view=1, point=(.5, .6), kind="surface"):
    return {"what": what, "kind": kind, "view": view, "point": list(point), "chance": chance}


def test_finds_hidden_target_with_few_questions():
    """The fridge is behind a divider; with no useful pins the robot explores by itself."""
    wins = 0
    for seed in range(6):
        np.random.seed(seed)
        box = {}

        def policy(req):
            for i, v in enumerate(box["a"].views):
                b = box["c"].fridge_box(v.frame.pose.yaw_deg) if v.closeup is None else None
                if b:
                    return _answer(target={"view": i, "box": b})
            return _answer()
        c, a, client = _agent(policy)
        box.update(c=c, a=a)
        res = a.run(15)
        if res["claimed"]:
            wins += 1
            assert res["reason"] == "identified" and client.looks == 1
            aim = math.degrees(math.atan2(2.7 - c.x, 2.7 - c.z)) - c.yaw
            assert abs((aim + 180) % 360 - 180) < 8   # and it is looking right at it
    assert wins >= 5, wins


def test_best_pin_first_then_never_again():
    visits = []
    _, a, client = _agent(lambda req: _answer(points=[
        _point("shelf", 10, view=0), _point("counter", 80, view=2), _point("counter again", 90, view=2)])
        if len(client.requests) == 1 else _answer())
    real = a._visit
    a._visit = lambda pin: (visits.append(pin.what), real(pin))
    a._look_around()
    assert [p.what for p in a.pins] == ["shelf", "counter"] and a.pins[1].chance == 90      # merged
    a.run(6)
    assert visits[0] == "counter"
    named = [v for v in visits if v != "unexplored edge of the map"]
    assert len(named) == len(set(named)), visits


def test_a_zero_chance_closes_a_pin_without_walking_there():
    n = []

    def policy(req):
        n.append(1)
        return _answer(points=[_point("table", 60)]) if len(n) == 1 else _answer(pins=[{"id": 1, "chance": 0}])
    _, a, client = _agent(policy)
    a._look_around()
    moved = a.recorder.path_len
    assert a._peek()                                  # zoomed in from here ...
    assert not a.pins[0].open and a.recorder.path_len == moved       # ... and that settled it
    captions = [p["text"] for p in client.requests[1]["messages"][1]["content"] if p["type"] == "text"]
    assert any("CLOSE-UP of pin 1 (table)" in t for t in captions)


def test_lookalike_is_remembered_and_search_goes_on():
    _, a, client = _agent(lambda req: _answer(target={"view": 1, "box": [.4, .5, .6, .7]})
                          if len(client.requests) == 1 else _answer())
    client.identify = {"shape": "", "what": "a vase", "is_target": False}
    res = a.run(3)
    assert not res["claimed"]
    assert "a vase" in client.requests[1]["messages"][1]["content"][0]["text"]


def test_bad_answers_are_survivable():
    _, a, _ = _agent(lambda req: _answer(
        target={"view": 9, "box": [1]}, pins=[{"id": 77, "chance": 5}],
        points=[_point("x", 5, view=8), _point("y", 5, point=[.5]), _point("z", 5, point=[7, -3])]))
    assert not a.run(3)["claimed"]


def test_referee_checks_where_the_robot_points():
    from types import SimpleNamespace as NS
    from agent import _pointed_at

    def thing(kind, x):
        return {"objectType": kind, "position": {"x": x, "y": 1.0, "z": 2.0},
                "axisAlignedBoundingBox": {"size": {"x": .08, "y": .08, "z": .08}}}
    c = NS(last_event=NS(metadata={"fov": 90.0, "objects": [thing("Apple", 0.0), thing("Tomato", 0.1)],
                                   "agent": {"position": {"x": 0, "y": .9, "z": 0}, "rotation": {"y": 0.0}}}))
    y = 0.5 + (1.576 - 1.0) / 2.0 / 2                 # where a thing 1 m high, 2 m ahead appears
    assert _pointed_at(c, (0.5, y)) == "Apple"
    assert _pointed_at(c, (0.5 + .1 / 2 / 2, y)) == "Tomato"         # 10 cm to the right: not the apple
    assert _pointed_at(c, (0.7, y)) is None and _pointed_at(c, (0.5, y + .1)) is None


def test_schema_is_strict():
    def walk(s):
        if s.get("type") == "object":
            assert s["additionalProperties"] is False and s["required"] == list(s["properties"])
            for p in s["properties"].values():
                walk(p)
        for sub in s.get("anyOf", []) + ([s["items"]] if "items" in s else []):
            walk(sub)
    walk(SURVEY_SCHEMA)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK: all points-of-interest tests pass")
