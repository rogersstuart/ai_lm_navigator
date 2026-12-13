"""Unit test for the Nav2-style Navigator recovery ladder (robot/navigator.py). Pure stdlib --
no GPU / THOR:  python tests/test_navigator.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.navigator import Navigator


class _Follower:
    c = object()
    arrive_m = 0.9

    def __init__(self, fail_n):
        self.calls = 0
        self.fail_n = fail_n        # return 'stuck' this many times, then 'arrived'

    def goto(self, goal, max_actions=60, log=False):
        self.calls += 1
        ok = self.calls > self.fail_n
        return {"status": "arrived" if ok else "stuck", "actions": 1, "dist": 0.4}


class _Rec:
    def __init__(self): self.steps = 0
    def step(self, c, a, **k): self.steps += 1


class _Grid:
    def update(self, f): pass


class _Sensor:
    def read(self): return None


def test_recovers_then_arrives():
    f = _Follower(fail_n=1)
    nav = Navigator(f, _Grid(), _Rec(), _Sensor())
    res = nav.navigate_to_pose((1.0, 1.0))
    assert res["status"] == "arrived" and f.calls == 2   # one recovery + retry


def test_aborts_after_retries():
    f = _Follower(fail_n=99)
    nav = Navigator(f, _Grid(), _Rec(), _Sensor())
    res = nav.navigate_to_pose((1.0, 1.0), retries=2)
    assert res["status"] == "stuck" and f.calls == 3     # initial + 2 retries, then give up


def test_object_on_a_counter_is_approached_from_the_floor_not_from_behind():
    """Regression: the cup on a wall-side counter was 'reachable' only through unexplored space
    behind the wall, so the robot turned away from it and drove into a corner."""
    import math
    from robot.mapping import OccupancyGrid
    from robot.planner import Planner
    g = OccupancyGrid(size_m=8.0, res_m=0.05)
    g.origin = (0.0, 0.0)
    def fill(x0, z0, x1, z1, v):
        a, b = g.world_to_cell(x0, z0), g.world_to_cell(x1, z1)
        g.log[a[1]:b[1], a[0]:b[0]] = v
    fill(-2, -2, 1, 2, -3.0)                          # known open floor ...
    fill(1, -2, 1.6, 2, 5.0)                          # ... a counter along the wall; unknown behind it
    p, cup = Planner(g), (1.3, 0.0)
    spot = p.standing_spot((-1.0, 1.0), cup)
    assert spot[0] < 0.85 and 0.45 <= math.dist(spot, cup) <= 1.0, spot
    assert all(x < 1.0 for x, _ in p.plan((-1.0, 1.0), spot))
    far = p.standing_spot((-1.0, 1.0), (3.0, 0.0))    # misjudged as beyond the wall: still stay inside
    assert far[0] < 1.0 and math.dist(far, (3.0, 0.0)) < math.dist((-1.0, 1.0), (3.0, 0.0))
    assert p.standing_spot(far, (3.0, 0.0)) is None   # as close as it gets -> stop, look again


if __name__ == "__main__":
    test_object_on_a_counter_is_approached_from_the_floor_not_from_behind()
    test_recovers_then_arrives()
    test_aborts_after_retries()
    print("OK: all navigator tests pass")
