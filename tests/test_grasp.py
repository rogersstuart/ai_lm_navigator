"""The grabbing subsystem: one box in, real contact physics, no language model anywhere. The depth model is
the real one. Needs setup_local.sh:  python tests/test_grasp.py"""

import inspect
import math
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

from robot import arm, drills, grasp, motion, space, stand, stereo, track
from robot.mujoco_sim import MujocoController, scenes_dir
from robot.space import Space
from robot.stand import Thing


def test_gpt_has_no_part_in_grabbing():
    """User's design: GPT gives one box; the subsystem decides everything else."""
    src = "".join(map(inspect.getsource, (grasp, track, space, stand, motion, stereo)))
    assert "brain" not in src and "openai" not in src.lower() and "chat" not in src


def _wall(s, x0, y0, x1, y1, z0, z1):
    v = s._voxels.reshape(*s.shape, 3)
    s.solid |= ((v > [x0, y0, z0]) & (v < [x1, y1, z1])).all(-1)
    s._field = None


def test_every_side_is_known_and_a_blocked_one_drops_out():
    """User: if it can be approached from several sides, that should be known."""
    cup = Thing(np.array([0.0, 0.0, 0.95]), 0.08, 0.10)

    def sides(s):
        s.weight += 1.0                               # (everything looked at)
        s.sum += 1.0
        s.around(cup)
        found = stand.search(s, cup, lambda x, y: 0.0)
        assert all(stand.room(s, o.q, o.at, o.gap) > 0 for o in found.options)
        return {int(o.at[0] > 0.2) - int(o.at[0] < -0.2) for o in found.options}, found
    free, _ = sides(Space([0, 0]))
    assert free == {-1, 0, 1}
    s = Space([0, 0])
    _wall(s, 0.10, -1, 0.14, 1, 0.3, 1.65)            # a wall on the right
    left, found = sides(s)
    assert 1 not in left and -1 in left, left
    assert found.options == sorted(found.options, key=lambda o: o.cost)


def test_the_arm_finds_its_way_round_an_obstacle():
    s = Space([0, 0.5])
    at = (0.0, 0.0, 0.0)
    a = arm.inverse([-0.28, 0.40, 1.0], [0, 0, -1.0], [1.0, 0, 0])[0]
    b = arm.inverse([0.28, 0.40, 1.0], [0, 0, -1.0], [1.0, 0, 0])[0]
    a, b = (q[~np.isnan(q[:, 0])][0] for q in (a, b))
    assert len(motion.path(s, a, b, at)) == 2         # nothing in the way: straight there
    _wall(s, -0.03, 0.1, 0.03, 1.0, 0.3, 1.10)        # a board between the two places
    way = motion.path(s, a, b, at, seconds=4)
    assert way is not None
    fine = np.vstack([np.linspace(p, q, 40) for p, q in zip(way, way[1:])])
    assert stand.room(s, fine, at, 0.0).min() > -0.004
    for box in ((0.08, 0.1, 0.12, 0.7), (0.44, 0.1, 0.48, 0.7), (0.08, 0.66, 0.48, 0.7), (0.08, 0.1, 0.48, 0.14)):
        _wall(s, *box, 0.3, 1.64)                     # the goal fenced in on all sides: it says so
    assert motion.path(s, a, b, at, seconds=1) is None


def _stereo_error(c):
    """(share of the picture measured, median error in metres) of two pictures from the moving hand."""
    pics, true = [], None
    for x in (-0.09, 0.09):
        q = arm.inverse([x, 0.34, 1.2], np.array([0, .93, -.37]), [1.0, 0, 0])[0]
        q = q[~np.isnan(q[:, 0])]
        now = c.arm()["q"]
        c.move_arm(*motion.timed(np.array([now, q[np.argmin(np.abs(q - now).max(1))]])), seconds=0.5)
        at = (c.x, c.z, c.yaw)
        believed, real = ([stand.to_map(v, at, i == 0) for i, v in enumerate(cam)]
                          for cam in (c.hand_camera(), arm.camera(c.real_arm()["q"])))
        pics.append((c.hand_image().copy(), *believed))
        true = c.camera.true_depth(*real) if true is None else true
    d = stereo.depth(pics[0][0], pics[1][0], pics[0][1:], pics[1][1:])
    ok = np.isfinite(d) & (true < 1.6) & (true > 0.4)
    return ok.mean(), np.median(np.abs(d - true)[ok])


def test_stereo_gives_true_distances(c):
    """Two pictures from the moving hand against the simulator's depth, around things on a counter. Also with
    play in the joints: the pictures themselves show how the camera was turned (stereo.level)."""
    mug = next(o for o in c.objects if o["type"] == "Mug")
    for loose, most in ((None, 0.01), (1, 0.017), (2, 0.017)):
        c.reset(start=(0.1, -0.9, drills._facing((0.1, -0.9), mug["pos"])))
        c.loosen(loose)
        share, off = _stereo_error(c)
        c.loosen(None)
        print(f"     play {loose}: stereo off by {off * 100:.1f} cm")
        assert share > 0.04 and off < most, (loose, share, off)


def _grabber(c, kind, at):
    o = next(o for o in c.objects if o["type"] == kind)
    c.reset(start=(*at, drills._facing(at, o["pos"])))
    sensor, grid, rec, follower, dbg = drills._robot(c, None, print)
    return grasp.Grabber(c, sensor, follower, rec, dbg=dbg, log=lambda *_: None), o


def test_one_box_gives_the_position(c):
    g, o = _grabber(c, "Mug", (0.1, -0.9))
    assert g.lock(drills.box_of(c, o["id"]))
    assert np.linalg.norm(g.target.p - o["pos"]) < 0.04, (g.target.p, o["pos"])
    off = g.target.p - g.target.ref.pos               # and it lies on the box's line of sight, nowhere else
    assert np.linalg.norm(off - (off @ g.target.line) * g.target.line) < 1e-6


def test_folded_arm_is_not_in_the_main_camera(c):
    g, _ = _grabber(c, "Mug", (0.1, -0.9))
    g._stow()
    pos, fwd, up = g._head_axes()
    assert not g._own_arm(pos, fwd, up, (640, 640)).any()


def test_picks_up_the_mug(c):
    g, o = _grabber(c, "Mug", (0.1, -0.9))
    before = o["pos"][2]
    got = g.grab(drills.box_of(c, o["id"]))
    assert got["grasped"] and c.held({"Mug"}) and not c.held({"Bread"}), got
    assert o["pos"][2] > before + 0.06
    c.reset()                                         # and a reset puts it back
    assert abs(o["pos"][2] - before) < 0.005 and not c.held({"Mug"})


def test_feels_an_obstacle(c):
    """Pushed against something it cannot pass, the arm stops and says how far it got."""
    c.reset(start=(0.1, -0.9, 90.0))
    q = c.arm()["q"]
    low = np.r_[0.5, q[1:]]
    c.move_arm(*motion.timed(np.array([q, low])))
    out = low.copy()
    out[1], out[2] = 0.0, 0.0                         # swing out, far below the counter top: into the oven
    r = c.move_arm(*motion.timed(np.array([low, out])), give=1.5)
    assert r["stopped"] is not None and r["stopped"] < 1.0


def test_a_close_look_corrects_the_aim():
    """The box in a close-up gives a new line of sight; with the known height that is a place."""
    eye, true = np.array([0.0, 0.0, 1.2]), np.array([0.10, 0.05, 0.95])
    ray = (true - eye) / np.linalg.norm(true - eye)
    assert np.allclose(grasp.on_line(eye, ray, np.array([0.02, 0.12, 0.95])), true)      # looking down: exact
    level = np.array([0.0, 1.0, 0.0])
    assert np.allclose(grasp.on_line(eye, level, np.array([0.08, 0.3, 1.2])), [0, 0.3, 1.2])


if __name__ == "__main__":
    test_a_close_look_corrects_the_aim()
    test_gpt_has_no_part_in_grabbing()
    test_every_side_is_known_and_a_blocked_one_drops_out()
    test_the_arm_finds_its_way_round_an_obstacle()
    print("  ok: sides and paths")
    if not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: no local kitchen (run ./setup_local.sh)")
        sys.exit(0)
    ctrl = MujocoController("FloorPlan10", 640, 640)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and fn.__code__.co_argcount:
            fn(ctrl)
            print("  ok:", name)
    ctrl.stop()
    print("OK: all grasping tests pass")
