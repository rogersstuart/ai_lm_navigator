"""Ties odometry (+ optional visual odometry) + EKF into a drop-in pose source.

In sim it observes the ground-truth pose ONLY to synthesize wheel/gyro odometry (what the
encoders/IMU would read); the EKF estimate itself never sees ground truth, so it drifts like the
real thing. When a VisualOdometry is attached, its metric (d, dyaw) estimate is fused with the
wheel/gyro delta by inverse-variance weighting before the EKF predict -- VO corrects wheel slip
and gyro-bias heading drift (the prioritized manipulation-grade improvement). Swap Odometry for
real sensor reads on the Pi and nothing else changes.
"""

from __future__ import annotations

import math


def _fuse(a, var_a, b, var_b):
    """Inverse-variance weighted mean of two estimates of the same quantity."""
    return (a * var_b + b * var_a) / (var_a + var_b)


class Localizer:
    def __init__(self, odom, ekf, vo=None) -> None:
        self.odom = odom
        self.ekf = ekf
        self.vo = vo
        self.last_gt: tuple[float, float, float] | None = None

    def observe(self, x, z, yaw_deg, rgb=None, depth=None, intr=None) -> None:
        """Feed latest ground-truth pose (for synthetic wheel/gyro odometry) and, if VO is on, the
        current frame. Advances the EKF only when the robot has moved."""
        self.last_gt = (x, z, yaw_deg)
        d, dth = self.odom.delta(x, z, yaw_deg)
        if d == 0.0 and dth == 0.0:
            return
        if self.vo is not None and rgb is not None and depth is not None and intr is not None:
            est = self.vo.update(rgb, depth, intr)
            if est is not None:
                d_vo, dth_vo, var_d, var_yaw = est
                var_d_w = max(self.odom.dn * abs(d), 0.02) ** 2
                var_th_w = max(self.odom.an * abs(dth), math.radians(1.0)) ** 2
                d = _fuse(d, var_d_w, d_vo, var_d)
                dth = _fuse(dth, var_th_w, dth_vo, var_yaw)
        self.ekf.predict(d, dth)

    def pose(self):
        return self.ekf.pose()

    def correct(self, known, seen) -> bool:
        """See EKF.correct: something that stands still shows how far the estimate has drifted."""
        return self.ekf.correct(known, seen)
