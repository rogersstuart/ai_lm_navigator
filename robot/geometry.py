"""Single-pixel back-projection: image (u, v) + depth -> world (x, y, z), using the same
camera->world basis as robot/mapping.py (Unity world: x right, y up, z forward; yaw about +y,
heading = (sin yaw, cos yaw); pitch = cameraHorizon, + = looking down). Used by perception to
place a detected object in the world from its image location + depth.
"""

from __future__ import annotations

import math


def pixel_to_world(u: float, v: float, d: float, pose, intr):
    xc = (u - intr.cx) / intr.fx * d            # camera-space (x right, y down, z forward)
    yc = (v - intr.cy) / intr.fy * d
    zc = d
    th, ph = math.radians(pose.yaw_deg), math.radians(pose.pitch_deg)
    st, ct, sp, cp = math.sin(th), math.cos(th), math.sin(ph), math.cos(ph)
    Fx, Fy, Fz = st * cp, -sp, ct * cp          # camera +Z (forward)
    Rx, Ry, Rz = ct, 0.0, -st                   # camera +X (right)
    Dx, Dy, Dz = -sp * st, -cp, -sp * ct        # camera +Y (down)
    wx = pose.x + zc * Fx + xc * Rx + yc * Dx
    wy = pose.cam_height + zc * Fy + xc * Ry + yc * Dy
    wz = pose.z + zc * Fz + xc * Rz + yc * Dz
    return wx, wy, wz
