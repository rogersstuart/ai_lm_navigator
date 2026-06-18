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
                       cam_height: float, min_pts: int = 50):
    """Estimate the metric scale that places predicted floor points at `cam_height` below the
    camera. `depth` is the raw (up-to-scale) monocular depth. Returns the scale factor, or None
    if too little floor is visible.

    Geometry (same camera->world basis as robot/mapping.py): a camera point at forward zc=depth,
    down yc=(v-cy)/f*depth has world height = cam_height - s*(zc*sin p + yc*cos p). Forcing floor
    points to height 0 gives s = cam_height / (zc*sin p + yc*cos p) per floor pixel; take the
    robust median over the lower image, where the floor lives.
    """
    h, w = depth.shape
    f = (h / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    cy = h / 2.0
    p = math.radians(pitch_deg)
    vs = np.arange(h, dtype=np.float32)[:, None]
    yc = (vs - cy) / f * depth                       # camera-down component (broadcasts over w)
    denom = depth * math.sin(p) + yc * math.cos(p)   # >0 => ray strikes below the camera (floor)

    cand = (denom > 0.1) & np.isfinite(depth) & (depth > 0)
    cand[: h // 2, :] = False                        # floor is in the lower image half
    if cand.sum() < min_pts:
        return None
    s = cam_height / denom[cand]
    s = s[(s > 0.2) & (s < 10.0)]                    # reject wild outliers (walls, objects)
    if s.size < min_pts:
        return None
    return float(np.median(s))
