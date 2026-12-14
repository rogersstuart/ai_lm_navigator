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


class WheelsAndImu:
    """Wheel encoders plus a small IMU chip (gyro + accelerometer), as a cheap real robot would have them.

    Distance comes from the wheels: exact counts, but the wheel size is known to half a percent only and tyres slip
    a little. Turning comes from the gyro, which does not care about slip. Its own errors: a scale error, and a
    bias that creeps with TIME, not with distance; whenever the robot stands still the bias is measured afresh, so
    what is left of it is small. The accelerometer is not used for position (integrated twice, its errors reach
    metres within a minute); it is what tells a bump from driving on, so that wheels spinning against a table do
    not count as distance -- here a blocked move simply counts as none. Same interface as Odometry."""

    SPEED, TURN = 0.45, 75.0                          # m/s and deg/s (gui/live.py), to know how long a move takes

    def __init__(self, wheel_scale: float = 0.005, slip: float = 0.01, gyro_scale: float = 0.005,
                 gyro_bias: float = 0.03, seed: int | None = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.wheel = 1.0 + self.rng.normal(0.0, wheel_scale)       # calibration errors: the same all along
        self.gyro = 1.0 + self.rng.normal(0.0, gyro_scale)
        self.slip, self.bias = slip, gyro_bias        # share of each move; deg/s left after standing still
        self.dn, self.an = slip, gyro_scale           # (what Localizer needs to weigh visual odometry against it)
        self.prev: tuple[float, float, float] | None = None

    def delta(self, x: float, z: float, yaw_deg: float):
        if self.prev is None:
            self.prev = (x, z, yaw_deg)
            return 0.0, 0.0
        px, pz, pyaw = self.prev
        self.prev = (x, z, yaw_deg)
        turned = _wrap_deg(yaw_deg - pyaw)
        mid = math.radians(pyaw + turned / 2)         # (as the estimate does it: along the mean heading)
        moved = (x - px) * math.sin(mid) + (z - pz) * math.cos(mid)
        if moved == 0.0 and turned == 0.0:
            return 0.0, 0.0
        seconds = abs(moved) / self.SPEED + abs(turned) / self.TURN
        d = moved * self.wheel + self.rng.normal(0.0, self.slip * abs(moved))
        dth = turned * self.gyro + self.rng.normal(0.0, self.bias) * seconds
        return d, math.radians(dth)
