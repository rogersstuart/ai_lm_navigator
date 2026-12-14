"""Exact 3D position of one thing, from ONE box in ONE picture. No language model, no depth model.

The box says in which direction the thing is, exactly: it lies somewhere on one straight line. The only
open question is HOW FAR along that line, and it stays the only question until the thing is grabbed:

  measure(shots)  pictures from other, known camera positions. For every possible distance, predict
                  where the boxed patch would be in each of them and compare: with the original picture
                  and with each other. The true distance is where everything agrees (plane-sweep stereo).

It is repeated from closer by, always against the ORIGINAL picture. So it can neither slide over to an
identical thing next to it (not on the line) nor lock on to a piece of counter it took for the target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass
class Shot:
    """A picture and exactly where it was taken from. World axes: x right, y forward, z up."""
    grey: np.ndarray
    f: float                                          # focal length and principal point, pixels
    cx: float
    cy: float
    pos: np.ndarray
    R: np.ndarray                                     # rows: image right, image down, viewing direction

    @classmethod
    def make(cls, rgb, pos, fwd, up, window=(0., 0., 1., 1.), fov=90.0):
        """`window`: which part of the full picture `rgb` shows (a close-up)."""
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = window
        full = w / (x1 - x0)                          # width of the whole picture at this resolution
        return cls(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), full / 2 / math.tan(math.radians(fov) / 2),
                   (0.5 - x0) * full, (0.5 - y0) * full, np.asarray(pos, float),
                   np.stack([np.cross(fwd, up), -np.asarray(up), fwd]))

    def project(self, p):
        """World point -> (u, v) pixel, and its depth along the viewing direction."""
        q = self.R @ (np.asarray(p) - self.pos)
        return np.array([self.f * q[0] / q[2] + self.cx, self.f * q[1] / q[2] + self.cy]), q[2]

    def ray(self, uv):
        d = np.array([(uv[0] - self.cx) / self.f, (uv[1] - self.cy) / self.f, 1.0]) @ self.R
        return d / np.linalg.norm(d)

    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])


def _homography(a: Shot, b: Shot, point, normal):
    """Maps pixels of `a` to pixels of `b` for the plane through `point` with `normal` (world)."""
    Rab, t = b.R @ a.R.T, b.R @ (a.pos - b.pos)
    n, p = a.R @ normal, a.R @ (point - a.pos)
    return b.K() @ (Rab + np.outer(t, n) / (n @ p)) @ np.linalg.inv(a.K())


class Target:
    SIDE = 48                                         # patches are compared at this many pixels
    GOOD = 0.55                                       # agreement below this is no measurement

    def __init__(self, shot: Shot, box) -> None:
        """`box` = (u0, v0, u1, v1) in pixels of `shot`."""
        self.ref, self.box = shot, np.asarray(box, float)
        self.line = shot.ray((self.box[:2] + self.box[2:]) / 2)
        self.p = None                                 # position, once measured
        self.quality = 0.0
        self.unsure = False                           # only a rough guess so far: ask for more agreement
        self.evidence: list = []                      # sets of pictures that have already agreed on it
        self.slack = 0.10                             # how far off along the line it may still be (m)

    # --- helpers -------------------------------------------------------------------
    @property
    def distance(self) -> float:
        """From where the original picture was taken."""
        return float((self.p - self.ref.pos) @ self.line)

    def at(self, distance) -> np.ndarray:
        return self.ref.pos + distance * self.line

    @property
    def size(self):
        """(width, height) as seen from the original picture, in metres."""
        return (self.box[2:] - self.box[:2]) * self.ref.project(self.p)[1] / self.ref.f

    def _grid(self, grow=1.12):
        """Sample points of the (slightly enlarged, so the outline is included) box, as pixels."""
        mid, half = (self.box[:2] + self.box[2:]) / 2, (self.box[2:] - self.box[:2]) / 2 * grow
        u, v = np.meshgrid(np.linspace(-1, 1, self.SIDE), np.linspace(-1, 1, self.SIDE))
        return np.stack([mid[0] + u * half[0], mid[1] + v * half[1]], -1)

    @staticmethod
    def _sample(shot, uv):
        """The picture at these points, as a zero-mean, unit-length vector (so that a dot product of two
        such vectors says how alike they are: 1 = identical up to brightness)."""
        m = uv.astype(np.float32)
        x = cv2.remap(shot.grey, m[..., 0], m[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).astype(np.float64).ravel()
        x -= x.mean()
        return x / (math.sqrt(x @ x) + 1e-3)

    def _looks(self, shot, point, grid, ref=None):
        """What `shot` shows where the patch would be if the thing were at `point`; None if outside."""
        ref = ref or self.ref
        if (shot.R @ (point - shot.pos))[2] < 0.05:
            return None
        n = ref.ray(ref.project(point)[0])
        q = np.concatenate([grid, np.ones(grid.shape[:2] + (1,))], -1) @ _homography(ref, shot, point, n).T
        uv = q[..., :2] / q[..., 2:]
        h, w = shot.grey.shape
        inside = (uv[..., 0] > 0) & (uv[..., 0] < w - 1) & (uv[..., 1] > 0) & (uv[..., 1] < h - 1)
        return self._sample(shot, uv) if inside.mean() > 0.9 else None

    def move(self, xy) -> None:
        """A better picture shows its middle to be at `xy` (on the floor plan): shift the line there."""
        shift = np.array([xy[0] - self.p[0], xy[1] - self.p[1], 0.0])
        self.ref, self.p = replace(self.ref, pos=self.ref.pos + shift), self.p + shift

    # --- second opinion: the time-of-flight sensor ---------------------------------------------
    def echo_says(self, readings, distance) -> int:
        """Could the thing be at this `distance`? `readings`: [(pos, fwd, up, zones, fov)] of the sensor in the hand,
        from different places. Above 0: so many of them have an echo where its front would be. Below 0: so many look
        right through where it would be. (Too coarse to aim by, but it can't be fooled by look-alikes.)"""
        p, yes, no = self.at(distance), 0, 0
        wide = float(min(self.box[2:] - self.box[:2])) * distance / self.ref.f
        for pos, fwd, up, zones, fov in readings:
            v, n, t = p - pos, zones.shape[0], math.tan(math.radians(fov / 2))
            z = v @ fwd
            if not 0.12 < z < 1.3:
                continue
            j, i = ((1 + v @ np.cross(fwd, up) / z / t) / 2 * n, (1 - v @ up / z / t) / 2 * n)
            if not (0 <= i < n and 0 <= j < n):
                continue
            z = zones[int(i), int(j)] - z             # > 0: the echo comes from behind its middle
            if not np.isfinite(z):
                continue
            blur = 0.015 + 0.04 * (v @ fwd)
            if z > wide / 2 + blur + 0.03:
                no += 1
            elif z > -wide / 2 - blur:
                yes += 1                              # (nearer still: something is in the way; says nothing)
        return yes if yes > no else -no

    # --- distance ------------------------------------------------------------------
    def agreement(self, shots, point, grid=None, patch=None, ref=None) -> float:
        """-1..1: how well the original picture and `shots` agree that the thing is at `point`."""
        grid = self._grid() if grid is None else grid
        patch = self._sample(self.ref, grid) if patch is None else patch
        seen = [v for v in (self._looks(s, point, grid, ref) for s in shots) if v is not None]
        need = max(2, (len(shots) + 1) // 2)
        if len(seen) < need:
            return -1.0
        V = np.array(seen)
        with_ref, each = V @ patch, V @ V.T
        among = (each.sum(1) - np.diag(each)) / (len(V) - 1)
        # From some heights it may be hidden behind something: judge by the better ones.
        return float(np.mean(np.sort(0.5 * with_ref + 0.5 * among)[-max(need, len(V) - 2):]))

    def measure(self, shots, near=0.25, far=6.0) -> bool:
        """Set the position from pictures taken at other known camera positions; False (and no change)
        if they don't agree on one. Earlier measurements keep their say: from a new side, an identical
        thing next to it can fit just as well, but not in the old pictures too."""
        grid = self._grid()
        patch = self._sample(self.ref, grid)

        def agree(d):
            now = self.agreement(shots, self.at(d), grid, patch)
            return float(np.mean([now] + [self.agreement(e, self.at(d), grid, patch) for e in self.evidence]))
        n = int(np.clip(260 * (1 / near - 1 / far), 60, 260))
        ds = 1 / np.linspace(1 / far, 1 / near, n)    # even steps in 1/distance = even pixel steps
        k = int(np.argmax([agree(d) for d in ds]))
        lo, hi = sorted((ds[min(k + 1, n - 1)], ds[max(k - 1, 0)]))
        for _ in range(3):                            # refine around the best
            fine = np.linspace(lo, hi, 11)
            j = int(np.argmax([agree(d) for d in fine]))
            lo, hi = fine[max(j - 1, 0)], fine[min(j + 1, 10)]
        d = float(np.clip((lo + hi) / 2, near, far))
        self.quality = self.agreement(shots, self.at(d), grid, patch)
        if self.quality < self.GOOD + (0.12 if self.unsure else 0):
            return False
        self.unsure = False
        self.p = self.at(d)
        self.evidence = (self.evidence + [shots])[-3:]
        return True

    def find_near(self, shots, sideways):
        """(agreement, place): where within `sideways` metres of `p` (level with it) the thing seems to be."""
        right = np.cross(self.line, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        ahead = np.cross([0, 0, 1.0], right)
        grid, best = self._grid(), (-1.0, self.p)
        patch = self._sample(self.ref, grid)
        for step in (0.012, 0.004):
            mid = best[1]
            span = sideways if step == 0.012 else 0.012
            for a in np.arange(-span, span + 1e-9, step):
                for b in np.arange(-span, span + 1e-9, step):
                    p = mid + a * right + b * ahead   # thing moved = original camera moved with it
                    moved = replace(self.ref, pos=self.ref.pos + p - self.p)
                    best = max(best, (self.agreement(shots, p, grid, patch, moved), p), key=lambda q: q[0])
        return best

    def recentre(self, shots, sideways) -> bool:
        """It may have been pushed: look for it up to `sideways` metres left and right of the line, at
        about the same distance, and lay the line through where it is now."""
        best = self.find_near(shots, sideways)
        self.quality = best[0]
        if self.quality < self.GOOD:
            return False
        self.ref = replace(self.ref, pos=self.ref.pos + best[1] - self.p)
        self.p = best[1]
        self.evidence = [shots]                       # older pictures show it where it no longer is
        return True
