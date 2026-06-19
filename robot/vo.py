"""Monocular visual odometry: estimate per-step motion (forward distance + heading change) from
consecutive RGB frames + their METRIC depth, via ORB feature matching + PnP.

This is the drift-reducer prioritized for manipulation-grade pose. It runs on the CPU (OpenCV)
and does NOT use the Hailo (the depth net owns that). Because we already have metric depth, PnP
yields METRIC translation directly -- no monocular scale ambiguity. Its (d, dyaw) estimate is
fused with wheel/gyro odometry in the localizer; it degrades gracefully (returns None) on
textureless walls / glare / motion blur, so the filter falls back to dead reckoning.

Convention (OpenCV camera: x right, y down, z forward): for a forward-facing camera on a ground
robot, forward travel ~= +z translation and robot yaw change ~= rotation about the camera y-axis.
NOTE: the yaw sign depends on rig conventions -- verify on the first Colab run and flip
`YAW_SIGN` if enabling VO makes heading drift worse rather than better.
"""

from __future__ import annotations

import math

import numpy as np

YAW_SIGN = -1.0          # camera y is DOWN, so robot yaw ~= -(rotation about camera y). Verify.


class VisualOdometry:
    def __init__(self, min_matches: int = 15, max_depth: float = 8.0) -> None:
        self.min_matches = min_matches
        self.max_depth = max_depth
        self.prev = None                  # (keypoints, descriptors, depth)
        self._cv = None

    def _cv2(self):
        if self._cv is None:
            import cv2
            self._cv = cv2
            self._orb = cv2.ORB_create(1000)
            self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        return self._cv

    def update(self, rgb, depth, intr):
        """Return (d_forward_m, dyaw_rad, var_d, var_yaw) since the last update, or None."""
        cv2 = self._cv2()
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        kps, des = self._orb.detectAndCompute(gray, None)
        depth = np.asarray(depth, dtype=np.float32)
        prev, self.prev = self.prev, (kps, des, depth)
        if prev is None or des is None or prev[1] is None:
            return None
        pkps, pdes, pdepth = prev
        matches = self._bf.match(pdes, des)
        if len(matches) < self.min_matches:
            return None

        K = np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]])
        h, w = pdepth.shape
        obj, img = [], []
        for m in matches:
            pu, pv = pkps[m.queryIdx].pt          # query = previous frame (has the 3D via depth)
            ui, vi = int(round(pu)), int(round(pv))
            if not (0 <= vi < h and 0 <= ui < w):
                continue
            dz = float(pdepth[vi, ui])
            if not (0.1 < dz < self.max_depth):
                continue
            obj.append([(pu - intr.cx) / intr.fx * dz, (pv - intr.cy) / intr.fy * dz, dz])
            img.append(kps[m.trainIdx].pt)        # train = current frame (2D observation)
        if len(obj) < self.min_matches:
            return None

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            np.asarray(obj, np.float64), np.asarray(img, np.float64), K, None,
            reprojectionError=3.0, iterationsCount=120)
        if not ok or inliers is None or len(inliers) < self.min_matches:
            return None

        R, _ = cv2.Rodrigues(rvec)               # prev->cur transform (R, tvec)
        t_motion = (-R.T @ tvec).ravel()         # camera motion expressed in the prev frame
        d_forward = float(t_motion[2])
        dyaw = YAW_SIGN * float(math.atan2(-R[0, 2], R[2, 2]))   # rotation about camera y-axis
        ninl = int(len(inliers))
        var_d = max(0.02, 1.0 / ninl) ** 2       # inlier-count driven: more inliers -> trust more
        var_yaw = max(math.radians(1.0), math.radians(60.0) / ninl) ** 2
        return d_forward, dyaw, var_d, var_yaw
