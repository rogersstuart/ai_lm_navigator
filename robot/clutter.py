"""What stands around the target, and from which side the arm can get to it.

The arm is a straight bar at the height of its hand: to take a cup, the strip between the robot and the
cup must hold nothing as tall as the cup. `Clutter` is a small height map of the table around the
target, made from pictures of it. The depth comes from the depth model, whose weak point is the overall
scale -- but how far away the TARGET is we know exactly (robot/track.py), so each depth picture is
scaled to make the target come out right. Close to it, everything else is then right to a few
centimetres too.
"""

from __future__ import annotations

import math

import numpy as np

from robot.mapping import _smeared

ARM_HALF = 0.085                                      # half the width of the hand and its open fingers (m)


class Clutter:
    RES, HALF = 0.03, 1.05                            # cell size, half the size of the map (m)
    BLUR = 0.05                                       # ignore this much around the target: a depth picture
    # is blurred at edges, and the target's own outline must not count as an obstacle

    def __init__(self, target, width: float, height: float, taller: float = 0.04) -> None:
        """`target` = its position (x, y, z of its middle); `width`, `height` = its size. What stands
        `taller` than its middle is in the arm's way (with less, the depth model cries wolf)."""
        self.taller = taller
        self.p, self.width, self.height = np.asarray(target, float), width, height
        self.n = int(2 * self.HALF / self.RES)
        self.votes = np.zeros((self.n, self.n), np.float32)           # > 0: something tall, < 0: clear
        self.seen = np.zeros((self.n, self.n), bool)

    @property
    def _limit(self) -> float:
        """Anything reaching above this is in the arm's way."""
        return self.p[2] + self.taller

    def _cells(self, x, y):
        return (np.floor((x - self.p[0] + self.HALF) / self.RES).astype(int),
                np.floor((y - self.p[1] + self.HALF) / self.RES).astype(int))

    def add(self, depth, pos, fwd, up, hand=False, fov=90.0) -> bool:
        """A depth picture (any scale) taken from `pos`, looking along `fwd`. False if the target isn't
        in it, so that it can't be scaled. `hand`: taken by the gripper camera, whose own open fingers
        are in the lower corners of the picture (and once were taken for an obstacle)."""
        h, w = depth.shape
        f = w / 2 / math.tan(math.radians(fov) / 2)
        R = np.stack([np.cross(fwd, up), -np.asarray(up), fwd])
        q = R @ (self.p - pos)
        if q[2] < 0.2:
            return False
        u, v = f * q[0] / q[2] + w / 2, f * q[1] / q[2] + h / 2
        r = max(2, int(0.3 * min(self.width, self.height) * f / q[2]))
        if not (r < u < w - r and r < v < h - r):
            return False
        there = np.median(depth[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1])
        d = depth * ((q[2] - 0.3 * self.width) / max(there, 0.05))    # (one sees its front, not its middle)
        ok = ~_smeared(d) & (d > 0.15) & (d < q[2] + 1.6)
        if hand:
            ok[int(0.52 * h):, :int(0.24 * w)] = ok[int(0.52 * h):, int(0.76 * w):] = False
        vv, uu = np.nonzero(ok)
        z = d[vv, uu]
        P = pos + np.stack([(uu - w / 2) / f * z, (vv - h / 2) / f * z, z], 1) @ R
        i, j = self._cells(P[:, 0], P[:, 1])
        keep = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n) & (P[:, 2] > 0.2) & (P[:, 2] < 1.6)
        i, j, P = i[keep], j[keep], P[keep]
        tall = np.zeros((self.n, self.n), np.int32)
        low = np.zeros_like(tall)
        high = P[:, 2] > self._limit
        np.add.at(tall, (i[high], j[high]), 1)
        np.add.at(low, (i[~high], j[~high]), 1)
        some = tall + low >= 3
        self.seen |= some
        self.votes[some] += np.where(tall[some] > 0.15 * (tall + low)[some], 1.0, -1.0)
        return True

    def strip(self, spot):
        """For a robot standing at `spot` (x, y): (how much is in the arm's way, how much of the strip
        nobody has seen yet), both 0..1 of the strip between robot and target."""
        back = np.asarray(spot, float) - self.p[:2]
        dist = math.hypot(*back)
        back /= dist
        side = np.array([-back[1], back[0]])
        along = np.arange(self.width / 2 + self.BLUR, max(dist - 0.18, self.width / 2 + self.BLUR + 0.03),
                          self.RES / 2)
        across = np.arange(-ARM_HALF, ARM_HALF + 1e-6, self.RES / 2)
        a, s = np.meshgrid(along, across, indexing="ij")
        i, j = self._cells(self.p[0] + a * back[0] + s * side[0], self.p[1] + a * back[1] + s * side[1])
        inside = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        i, j = np.clip(i, 0, self.n - 1), np.clip(j, 0, self.n - 1)
        tall = inside & self.seen[i, j] & (self.votes[i, j] > 0)
        # One object is enough to stop the arm, however short: look at rows across the strip.
        return float((tall.mean(1) > 0.12).mean()), float((~(inside & self.seen[i, j])).mean())

    def in_the_way(self, spot, sure=0.03) -> bool:
        """`sure`: how many metres of the strip must be occupied to say so."""
        rows = max(math.dist(spot, self.p[:2]) - 0.18 - self.width / 2 - self.BLUR, 0.03)
        return self.strip(spot)[0] * rows > sure      # (a centimetre or two is just noise)

    def picture(self) -> np.ndarray:
        """For people: brown = clear table or floor, red = too tall, grey = not seen, dot = target."""
        img = np.full((self.n, self.n, 3), 120, np.uint8)
        img[self.seen] = (222, 205, 178)
        img[self.seen & (self.votes > 0)] = (205, 60, 45)
        m = self.n // 2
        img[m - 1:m + 2, m - 1:m + 2] = (216, 27, 120)
        return np.flipud(img.transpose(1, 0, 2))
