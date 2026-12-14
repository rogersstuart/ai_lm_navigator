"""Unit test for the EKF + odometry (robot/estimator.py, robot/odometry.py). Pure numpy:
    python tests/test_estimator.py   (or: pytest tests/)

Perfect (noise-free) odometry must dead-reckon the ground-truth path exactly; adding noise must
produce real but bounded drift.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.estimator import EKF
from robot.odometry import Odometry


def _unicycle(p, d, dth_deg):
    x, z, yaw = p
    thm = math.radians(yaw) + math.radians(dth_deg) / 2
    return (x + d * math.sin(thm), z + d * math.cos(thm), yaw + dth_deg)


def _gt_path():
    # THOR-like: pure translations (0.25 m) and pure rotations (30 deg).
    moves = [(0.25, 0)] * 4 + [(0, 30)] * 3 + [(0.25, 0)] * 4 + [(0, -30)] * 2 + [(0.25, 0)] * 3
    p = (1.0, -2.0, 45.0)
    path = [p]
    for d, dth in moves:
        p = _unicycle(p, d, dth)
        path.append(p)
    return path


def _run(noise):
    path = _gt_path()
    odom = Odometry(dist_noise=noise, ang_noise=noise, seed=1)
    ekf = EKF(*path[0])
    odom.delta(*path[0])                       # seed
    for p in path[1:]:
        ekf.predict(*odom.delta(*p))
    ex, ez, ey = ekf.pose()
    gx, gz, gy = path[-1]
    return math.hypot(ex - gx, ez - gz), abs((ey - gy + 180) % 360 - 180)


def test_perfect_odometry_reconstructs_truth():
    perr, yerr = _run(0.0)
    assert perr < 1e-6 and yerr < 1e-6


def test_noise_causes_bounded_drift():
    perr, yerr = _run(0.05)
    assert perr > 0.0           # it really drifts
    assert perr < 1.0           # but stays sane over ~2.75 m travelled


def test_yaw_covariance_grows_on_straight_runs():
    import numpy as np
    from robot.estimator import EKF
    e = EKF(0.0, 0.0, 0.0)
    y0 = e.P[2, 2]
    for _ in range(20):
        e.predict(0.25, 0.0)              # drive straight: no turning
    assert e.P[2, 2] > y0                 # gyro-bias drift -> yaw uncertainty must grow (k_drift)
    assert np.allclose(e.P, e.P.T)        # covariance stays symmetric


def test_wheels_and_imu_drift_little_but_do_drift():
    from robot.odometry import WheelsAndImu
    off = []
    for seed in range(40):
        path = _gt_path()
        odom, ekf = WheelsAndImu(seed=seed), EKF(*path[0])
        odom.delta(*path[0])
        for p in path[1:]:
            ekf.predict(*odom.delta(*p))
        x, z, yaw = ekf.pose()
        off.append((math.hypot(x - path[-1][0], z - path[-1][1]), abs((yaw - path[-1][2] + 180) % 360 - 180)))
    far, turned = zip(*off)
    assert 0.002 < sorted(far)[20] < 0.06 and max(turned) < 4.0, (sorted(far)[20], max(turned))


def test_encoders_must_count_all_the_time():
    """Turn, then drive: read once after both, it looks like one straight line in between. Read each time it is right."""
    from robot.odometry import WheelsAndImu
    perfect = dict(wheel_scale=0, slip=0, gyro_scale=0, gyro_bias=0)
    for every in (1, 2):
        path, p = [(0.0, 0.0, 0.0)], (0.0, 0.0, 0.0)
        for _ in range(4):
            for d, turn in ((0, 60), (0.3, 0)):
                p = _unicycle(p, d, turn)
                path.append(p)
        odom, ekf = WheelsAndImu(**perfect), EKF(*path[0])
        for q in path[::every]:
            ekf.predict(*odom.delta(*q))
        off = math.hypot(ekf.pose()[0] - path[-1][0], ekf.pose()[1] - path[-1][1])
        assert (off < 1e-6) if every == 1 else (off > 0.05), (every, off)


def test_a_landmark_takes_the_drift_out():
    """True pose known, estimate off: seeing one fixed thing from two sides brings it back."""
    e = EKF(0.04, -0.03, 1.0, floor_pos=1e-6, floor_yaw=1e-7)                  # really at (0, 0), facing 0
    for k in range(3):
        e.P += [[1e-3, 0, 0], [0, 1e-3, 0], [0, 0, 1e-4]]
        for mark in ((0.2, 1.0), (-0.9, 0.5)):
            x, z, yaw = e.s                           # where it believes to see it: true view, believed pose
            fwd, right = mark[1], mark[0]
            seen = (x + fwd * math.sin(yaw) + right * math.cos(yaw), z + fwd * math.cos(yaw) - right * math.sin(yaw))
            assert e.correct(mark, seen)
    x, z, yaw = e.pose()
    assert math.hypot(x, z) < 0.01 and abs(yaw) < 0.5, (x, z, yaw)
    assert not e.correct((0.2, 1.0), (1.2, 1.0))      # a metre: that is no drift


if __name__ == "__main__":
    test_perfect_odometry_reconstructs_truth()
    test_noise_causes_bounded_drift()
    test_yaw_covariance_grows_on_straight_runs()
    test_wheels_and_imu_drift_little_but_do_drift()
    test_encoders_must_count_all_the_time()
    test_a_landmark_takes_the_drift_out()
    print("OK: all estimator tests pass")
