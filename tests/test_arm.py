"""The SCARA arm's kinematics against MuJoCo's, and its closed-form inverse:  python tests/test_arm.py"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot import arm


def _model():
    import mujoco
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    arm.add_arm(spec)
    m = spec.compile()
    return mujoco, m, mujoco.MjData(m)


def test_forward_matches_the_simulated_arm():
    mujoco, m, d = _model()
    rng = np.random.default_rng(0)
    for q in rng.uniform(arm.LOW, arm.HIGH, (200, 6)):
        for name, v in zip(arm.JOINTS, q):
            d.joint(name).qpos = v
        mujoco.mj_forward(m, d)
        f = arm.forward(q)
        tip = d.geom("left").xpos, d.geom("right").xpos
        mid = (tip[0] + tip[1]) / 2 + (arm.TO_GRIP - arm.TO_PALM - arm.FINGER / 2) * f["out"]
        assert np.allclose(mid, f["grip"], atol=1e-6), (q, mid, f["grip"])
        across = (tip[1] - tip[0]) / np.linalg.norm(tip[1] - tip[0])
        assert np.allclose(across, f["close"], atol=1e-6)
        assert np.allclose(d.geom("eye").xpos, f["palm"] + arm.CAMERA_UP * f["above"] - .004 * f["out"], atol=1e-6)
        assert np.allclose(d.geom("wrist_hub").xpos, f["wrist"], atol=1e-6)


def test_inverse_is_exact():
    rng = np.random.default_rng(1)
    q = rng.uniform(arm.LOW, arm.HIGH, (4000, 6))
    q[:1000, 4], q[:1000, 5] = math.pi / 2, 0         # straight down is the most used
    f = arm.forward(q)
    s = arm.inverse(f["grip"], f["out"], f["close"])
    found = ~np.isnan(s[..., 0])
    steep = (np.abs(q[:, 4] - math.pi / 2) < 0.13) & (np.arange(4000) >= 1000)       # (these it rounds to straight down)
    flipped = q[:, 4] > math.pi / 2
    assert found.any(1)[~steep & ~flipped].all()
    g = arm.forward(np.where(np.isnan(s), 0, s))
    off = np.linalg.norm(g["grip"] - f["grip"][:, None], axis=-1)
    assert off[found & ~steep[:, None]].max() < 1e-6
    turn = np.abs((g["close"] * f["close"][:, None]).sum(-1))          # either way round is the same grip
    assert turn[found & ~steep[:, None]].min() > 1 - 1e-6
    assert (g["out"] * f["out"][:, None]).sum(-1)[found & ~steep[:, None]].min() > 1 - 1e-6


def test_folded_arm_stays_inside_the_robot():
    c, r = arm.balls(arm.STOWED, gap=0.0)
    assert (np.hypot(c[:, 0], c[:, 1]) + r).max() < 0.2, (np.hypot(c[:, 0], c[:, 1]) + r).max()


def test_balls_cover_the_arm():
    mujoco, m, d = _model()
    rng = np.random.default_rng(2)
    names = [g for g in ("upper", "fore", "wrist", "pitch", "palm", "left", "right")]
    for q in rng.uniform(arm.LOW, arm.HIGH, (50, 6)):
        for name, v in zip(arm.JOINTS, q):
            d.joint(name).qpos = v
        for s in ("left", "right"):
            d.joint(s).qpos = arm.OPENING / 2
        mujoco.mj_forward(m, d)
        c, r = arm.balls(q)
        for n in names:
            g = m.geom(n).id
            corners = d.geom_xpos[g] + (np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T
                                        * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
            gap = (np.linalg.norm(corners[:, None] - c, axis=-1) - r).min(1)
            assert gap.max() < 0.014, (n, gap.max())


def test_loose_joints_fool_the_encoders_a_little():
    """With play in the joints the hand is some millimetres from where the encoders say, and never exactly right."""
    from robot.mujoco_sim import MujocoController
    from robot import motion
    c = MujocoController("FloorPlan10", 300, 300)
    c.loosen(3)
    off = []
    for k in range(4):
        goal = arm.STOWED + np.array([0.1, 0, 0, 0.3 * (k % 2), 0, 0])
        path, times = motion.timed(np.array([c.arm()["q"], goal]))
        c.move_arm(path, times, seconds=0.4)
        assert np.abs(c.arm()["q"] - goal).max() < 0.03          # it believes it has arrived
        off.append(1000 * np.linalg.norm(arm.forward(c.arm()["q"])["grip"] - arm.forward(c.real_arm()["q"])["grip"]))
    assert 0.1 < max(off) < 20, off
    c.loosen(None)
    assert np.array_equal(c.arm()["q"], c.real_arm()["q"])
    c.stop()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("  ok:", name)
    print("OK: all arm tests pass")
