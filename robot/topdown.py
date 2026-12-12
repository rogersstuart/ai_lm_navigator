"""Top-down map picture for the vision brain: the depth-built occupancy grid drawn HEADING-UP
(the way the robot faces is always up, its left is image-left), so it lines up with the camera
view. Numbered circles are unexplored edges the brain can pick with the `explore` action.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

UNKNOWN, FREE, WALL = (128, 128, 128), (255, 255, 255), (0, 0, 0)


def render_topdown(grid, pose, objects=(), frontiers=(), target: str = "", size: int = 512):
    """(size, size, 3) uint8 map centred on the robot. `objects` = [(label, (x, z))],
    `frontiers` = [(number, (x, z))]."""
    th = math.radians(pose.yaw_deg)
    st, ct = math.sin(th), math.cos(th)
    p = grid.prob()
    known = np.argwhere((p < grid.free_thr) | (p > grid.occ_thr))
    half = 2.0                                        # metres from the robot to the image edge
    if known.size:
        ax, az = grid.world_to_cell(pose.x, pose.z)
        far = np.abs(known - np.array([az, ax])).max() * grid.res
        half = float(np.clip(far + 0.5, 2.0, 7.0))
    ppm = size / (2.0 * half)

    rows, cols = np.mgrid[0:size, 0:size]
    right, fwd = (cols + 0.5 - size / 2) / ppm, (size / 2 - rows - 0.5) / ppm
    gx, gz = grid._cells(pose.x + fwd * st + right * ct, pose.z + fwd * ct - right * st)
    inb = (gx >= 0) & (gx < grid.n) & (gz >= 0) & (gz < grid.n)
    pv = np.full((size, size), 0.5, dtype=np.float32)
    pv[inb] = p[gz[inb], gx[inb]]
    img = np.full((size, size, 3), UNKNOWN, np.uint8)
    img[pv < grid.free_thr] = FREE
    img[pv > grid.occ_thr] = WALL

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)

    def px(xz):
        dx, dz = xz[0] - pose.x, xz[1] - pose.z
        return size / 2 + (dx * ct - dz * st) * ppm, size / 2 - (dx * st + dz * ct) * ppm

    for label, xz in objects:
        x, y = px(xz)
        is_t = label.lower() == target.lower()
        col, r = ((230, 0, 230), 6) if is_t else ((220, 120, 0), 4)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        d.text((x + r + 2, y - 6), label[:16], fill=col)
    for num, xz in frontiers:
        x, y = px(xz)
        d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=(0, 90, 255))
        d.text((x, y), str(num), fill=(255, 255, 255), anchor="mm")
    c = size / 2
    d.polygon([(c, c - 13), (c - 9, c + 9), (c + 9, c + 9)], fill=(220, 0, 0))
    d.line([(12, size - 12), (12 + ppm, size - 12)], fill=(220, 0, 0), width=3)
    d.text((12, size - 28), "1 m", fill=(220, 0, 0))
    return np.asarray(im)
