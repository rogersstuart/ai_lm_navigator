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
        agent.run_episode(c, NS(brain="vision", depth="thor"))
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


if __name__ == "__main__":
    if not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: no local kitchen (run ./setup_local.sh)")
        sys.exit(0)
    ctrl = MujocoController("FloorPlan10", 160, 160)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(ctrl)
    ctrl.stop()
    print("OK: all MuJoCo simulator tests pass")
