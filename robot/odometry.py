"""Synthetic wheel-encoder + gyro odometry for the sim.

Derives the per-step forward distance and heading change from consecutive ground-truth poses,
then corrupts them with realistic noise (+ optional systematic scale bias / miscalibration), so
the EKF runs on the kind of drifting measurements a real robot's encoders/IMU produce. The
ground-truth pose is used ONLY to synthesize what the sensors would read -- it is never fed to
the estimate. On the Pi this class is replaced by real encoder/IMU reads; the EKF is unchanged.
"""

from __future__ import annotations

import math

import numpy as np


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Odometry:
    def __init__(self, dist_noise: float = 0.03, ang_noise: float = 0.03,
                 dist_bias: float = 0.0, ang_bias: float = 0.0,
                 gyro_bias_std: float = 0.0, seed: int | None = 0) -> None:
        self.dn, self.an = dist_noise, ang_noise     # relative (per-unit) Gaussian noise
        self.db, self.ab = dist_bias, ang_bias       # systematic scale error (miscalibration)
        self.rng = np.random.default_rng(seed)
        # A real gyro has a slowly-varying BIAS (a constant per episode here) that integrates into
        # unbounded heading drift independent of distance -- the dominant dead-reckoning error.
        self.gyro_bias = float(self.rng.normal(0.0, gyro_bias_std)) if gyro_bias_std > 0 else 0.0
        self.prev: tuple[float, float, float] | None = None

    def delta(self, x: float, z: float, yaw_deg: float):
        """Measured (forward distance m, heading change rad) since the last call. First call seeds
        and returns zero."""
        if self.prev is None:
            self.prev = (x, z, yaw_deg)
            return 0.0, 0.0
        px, pz, pyaw = self.prev
        self.prev = (x, z, yaw_deg)
        pr = math.radians(pyaw)
        d_true = (x - px) * math.sin(pr) + (z - pz) * math.cos(pr)    # signed forward distance
        dth_true = math.radians(_wrap_deg(yaw_deg - pyaw))
        d = d_true * (1.0 + self.db) + self.rng.normal(0.0, self.dn * abs(d_true))
        dth = (dth_true * (1.0 + self.ab) + self.gyro_bias
               + self.rng.normal(0.0, self.an * abs(dth_true)))
        return d, dth
