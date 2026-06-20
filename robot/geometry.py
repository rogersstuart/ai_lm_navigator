"""Single-pixel back-projection: image (u, v) + depth -> world (x, y, z), using the same
camera->world basis as robot/mapping.py (Unity world: x right, y up, z forward; yaw about +y,
heading = (sin yaw, cos yaw); pitch = cameraHorizon, + = looking down). Used by perception to
place a detected object in the world from its image location + depth.
"""

from __future__ import annotations

import math


def _ray_dir(u: float, v: float, pose, intr):
    """Unit-ish world direction of the camera ray through pixel (u, v) (same basis as below)."""
    xc = (u - intr.cx) / intr.fx
    yc = (v - intr.cy) / intr.fy
    zc = 1.0
    th, ph = math.radians(pose.yaw_deg), math.radians(pose.pitch_deg)
    st, ct, sp, cp = math.sin(th), math.cos(th), math.sin(ph), math.cos(ph)
    Fx, Fy, Fz = st * cp, -sp, ct * cp
    Rx, Ry, Rz = ct, 0.0, -st
    Dx, Dy, Dz = -sp * st, -cp, -sp * ct
    return (zc * Fx + xc * Rx + yc * Dx,
            zc * Fy + xc * Ry + yc * Dy,
            zc * Fz + xc * Rz + yc * Dz)


def pixel_to_world(u: float, v: float, d: float, pose, intr):
    dx, dy, dz = _ray_dir(u, v, pose, intr)
    return pose.x + d * dx, pose.cam_height + d * dy, pose.z + d * dz


def floor_intersection(u: float, v: float, pose, intr):
    """World (x, z) where the ray through pixel (u, v) meets the floor plane y=0 -- exact for an
    object resting on the floor, immune to reflective depth (uses only pose + cam_height + intr).
    Returns None if the ray doesn't point downward to the floor."""
    dx, dy, dz = _ray_dir(u, v, pose, intr)
    if dy >= -1e-6:                              # not heading down -> never reaches the floor
        return None
    t = -pose.cam_height / dy                    # cam_height + t*dy = 0
    if t <= 0:
        return None
    return pose.x + t * dx, pose.z + t * dz
