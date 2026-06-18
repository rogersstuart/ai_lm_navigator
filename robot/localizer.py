"""Ties odometry + EKF into a drop-in pose source.

In sim it observes the ground-truth pose ONLY to synthesize odometry (what the encoders/IMU
would read); the EKF estimate itself never sees ground truth, so it drifts like the real thing.
Swap Odometry for real sensor reads on the Pi and nothing else changes.
"""

from __future__ import annotations


class Localizer:
    def __init__(self, odom, ekf) -> None:
        self.odom = odom
        self.ekf = ekf
        self.last_gt: tuple[float, float, float] | None = None

    def observe(self, x: float, z: float, yaw_deg: float) -> None:
        """Feed the latest ground-truth pose; advances the EKF only when the robot has moved."""
        self.last_gt = (x, z, yaw_deg)
        d, dth = self.odom.delta(x, z, yaw_deg)
        if d != 0.0 or dth != 0.0:
            self.ekf.predict(d, dth)

    def pose(self):
        return self.ekf.pose()
