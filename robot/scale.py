"""Metric scale recovery for monocular depth -- the way a real single-camera robot does it,
not a magic constant.

A monocular depth net is only correct up to an unknown global scale. A real robot recovers
that scale from physical cues it actually has:

  - GROUND PLANE (implemented here): the camera's height above the floor is a known robot spec
    (where you mount the camera). The predicted floor points must lie at that height, which
    fixes the scale every frame -- standard in monocular visual odometry / ADAS. Needs the
    floor to be partly visible (it usually is); when it isn't, the caller reuses the last scale.

  - ODOMETRY (Stage 3): a known travelled distance from the wheel encoders / IMU gives an
    independent metric reference; fusing it with the ground-plane estimate hardens scale when
    the floor is occluded. Hook point: combine with `ground_plane_scale` in the EKF stage.
"""

from __future__ import annotations

import math

import numpy as np


def ground_plane_scale(depth: np.ndarray, fov_deg: float, pitch_deg: float,
                       cam_height: float, min_frac: float = 0.01):
    """Estimate the metric scale that puts the FLOOR `cam_height` below the camera. `depth` is the
    raw (up-to-scale) monocular depth. Returns the scale, or None if no level surface is visible.

    Every pixel's ray ends some distance BELOW the camera ("drop"). On a level surface the drop is
    constant while the forward distance changes, and no level surface is lower than the floor, so
    the floor is the level surface with the largest drop. (Assuming the lower half of the image is
    floor, as this once did, counts countertops too and more than doubled every distance in a
    kitchen.) If only a countertop is in view it is mistaken for the floor, so callers should
    combine several frames -- see ScaleTracker.
    """
    k = max(1, depth.shape[0] // 160)                # ~160 rows is plenty, and fast
    d = depth[::k, ::k].astype(np.float64)
    h = d.shape[0]
    f = (h / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    p = math.radians(pitch_deg)
    v = ((np.arange(h) + 0.5 - h / 2.0) / f)[:, None]
    drop = d * (math.sin(p) + v * math.cos(p))
    fwd = d * (math.cos(p) - v * math.sin(p))
    with np.errstate(invalid="ignore"):
        slope = np.abs(np.gradient(drop, axis=0)) / np.maximum(np.abs(np.gradient(fwd, axis=0)), 1e-6)
        side = np.abs(np.gradient(drop, axis=1))
        level = (drop > 0.1) & (slope < 0.25) & (side < 0.02 * drop)
    x = np.log(drop[level])
    if x.size < min_frac * d.size:
        return None
    edges = np.arange(math.log(0.1), math.log(12.0), 0.05)
    votes = np.convolve(np.histogram(x, edges)[0], np.ones(3), "same")
    strong = np.flatnonzero(votes >= min_frac * d.size)
    if not strong.size:
        return None
    b = strong[-1]                                   # lowest well-supported surface ...
    while b > 0 and votes[b - 1] > votes[b]:
        b -= 1                                       # ... at the peak of its votes
    floor = x[np.abs(x - (edges[b] + 0.025)) < 0.1]
    return float(cam_height / math.exp(np.median(floor)))


class ScaleTracker:
    """Steady scale from noisy per-frame estimates. For one camera + one depth model the true scale
    varies little, and mistakes are one-sided (a countertop taken for the floor reads too LARGE), so
    the baseline is a low percentile of recent frames; a frame that agrees with it is used as is."""

    def __init__(self, default: float, window: int = 20, pct: float = 30.0, band: float = 1.3):
        self.value, self.window, self.pct, self.band = default, window, pct, band
        self._recent: list = []

    def update(self, estimate) -> float:
        if estimate is not None:
            self._recent = (self._recent + [estimate])[-self.window:]
        if self._recent:
            base = float(np.percentile(self._recent, self.pct, method="lower"))
            near = estimate is not None and base / self.band < estimate < base * self.band
            self.value = estimate if near else base
        return self.value
