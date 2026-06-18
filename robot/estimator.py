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
                 drift_var: float = 1e-6) -> None:
        self.s = np.array([x, z, math.radians(yaw_deg)], dtype=np.float64)
        self.P = np.diag([1e-4, 1e-4, 1e-4]).astype(np.float64)
        self.kd = dist_var_per_m      # process variance added per metre travelled
        self.kth = ang_var_per_rad    # process variance added per radian turned
        self.drift = drift_var        # tiny per-step variance so P never collapses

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
        M = np.diag([self.kd * abs(d), self.kth * abs(dtheta)])   # measurement noise grows w/ motion
        self.P = F @ self.P @ F.T + G @ M @ G.T
        self.P[np.diag_indices(3)] += self.drift

    def pose(self):
        return float(self.s[0]), float(self.s[1]), math.degrees(self.s[2])

    def sigma(self):
        """Std-dev of (x, z, yaw[rad]) -- the filter's own uncertainty estimate."""
        return tuple(float(np.sqrt(max(0.0, self.P[i, i]))) for i in range(3))
