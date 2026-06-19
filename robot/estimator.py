"""3-state EKF for planar localization: state [x, z, yaw], in AI2-THOR world coords (x, z ground
plane; yaw about +y, heading = (sin yaw, cos yaw)).

Predict-only dead reckoning from odometry (wheel encoders + gyro) -- the same math as
ai_lm_simulator's estimator, adapted from its (x, y) frame to (x, z). There is NO correction
step yet: continuous THOR homes have no known maze walls to snap to (v1 corrected with lidar
wall-snap), so the pose drifts honestly with travelled distance. A map scan-match correction is
the Stage 3.5 stretch; on hardware a magnetometer heading or loop closure would bound yaw.
"""

from __future__ import annotations

import math

import numpy as np


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class EKF:
    def __init__(self, x: float, z: float, yaw_deg: float,
                 dist_var_per_m: float = 9e-4, ang_var_per_rad: float = 4e-3,
                 yaw_drift_var_per_m: float = 3e-4,
                 floor_pos: float = 1e-5, floor_yaw: float = 5e-5) -> None:
        self.s = np.array([x, z, math.radians(yaw_deg)], dtype=np.float64)
        self.P = np.diag([1e-4, 1e-4, 1e-4]).astype(np.float64)
        self.kd = dist_var_per_m       # position process variance per metre travelled
        self.kth = ang_var_per_rad     # heading process variance per radian turned
        self.kdrift = yaw_drift_var_per_m  # heading drifts with DISTANCE too (gyro bias) -- the
        #                                    term v1 had and the first port dropped; without it the
        #                                    filter is overconfident in yaw on straight runs.
        self.floor_pos = floor_pos     # absolute per-step variance floor (grows P even at rest /
        self.floor_yaw = floor_yaw     # pure rotation, where motion-proportional terms vanish)

    def predict(self, d: float, dtheta: float) -> None:
        """Propagate with a measured forward distance `d` (m) and heading change `dtheta` (rad)."""
        x, z, th = self.s
        thm = th + 0.5 * dtheta
        s, c = math.sin(thm), math.cos(thm)
        self.s = np.array([x + d * s, z + d * c, _wrap(th + dtheta)])
        F = np.array([[1.0, 0.0, d * c],          # d(state')/d(state)
                      [0.0, 1.0, -d * s],
                      [0.0, 0.0, 1.0]])
        G = np.array([[s, 0.5 * d * c],            # d(state')/d(measurement [d, dtheta])
                      [c, -0.5 * d * s],
                      [0.0, 1.0]])
        # input noise: distance var grows with |d|; heading var grows with |dtheta| AND with |d|
        # (gyro bias integrates over distance/time even on a straight run).
        M = np.diag([self.kd * abs(d), self.kth * abs(dtheta) + self.kdrift * abs(d)])
        self.P = F @ self.P @ F.T + G @ M @ G.T
        self.P[0, 0] += self.floor_pos
        self.P[1, 1] += self.floor_pos
        self.P[2, 2] += self.floor_yaw
        self.P = 0.5 * (self.P + self.P.T)        # keep symmetric (mandatory before corrections)

    def pose(self):
        return float(self.s[0]), float(self.s[1]), math.degrees(self.s[2])

    def sigma(self):
        """Std-dev of (x, z, yaw[rad]) -- the filter's own uncertainty estimate."""
        return tuple(float(np.sqrt(max(0.0, self.P[i, i]))) for i in range(3))
