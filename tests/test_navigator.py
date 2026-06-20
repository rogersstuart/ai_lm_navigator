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


if __name__ == "__main__":
    test_recovers_then_arrives()
    test_aborts_after_retries()
    print("OK: all navigator tests pass")
