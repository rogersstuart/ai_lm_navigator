"""Exact 3D position of one thing, from ONE box in ONE picture. No language model, no depth model.

`Target(shot, box)` locks on to what is inside the box. The box fixes the direction to the object, so
the only unknown is its distance:

  measure(shots)  pictures from known camera positions: for every possible distance, predict how the
                  boxed patch would look in each of them, and keep the distance where all agree
                  (plane-sweep stereo).
  follow(shot)    after moving: predict where the patch should now be, find it nearby, and sharpen the
                  position with the new line of sight. The patch is refreshed as the view changes.

Because it follows the same patch of pixels, it cannot jump to a similar object somewhere else; if the
match is poor it says so instead of guessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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


def _score(patch, image):
    """Normalized correlation, 1 = identical up to brightness."""
    a, b = patch - patch.mean(), image - image.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-6))


def intersect(rays):
    """Point closest to all rays [(origin, unit direction)], and its RMS distance to them (m)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, n in rays:
        Q = np.eye(3) - np.outer(n, n)
        A, b = A + Q, b + Q @ o
    p = np.linalg.solve(A, b)
    return p, math.sqrt(np.mean([np.sum(((np.eye(3) - np.outer(n, n)) @ (p - o)) ** 2) for o, n in rays]))


class Target:
    SIDE = 48                                         # patches are compared at this many pixels

    def __init__(self, shot: Shot, box) -> None:
        """`box` = (u0, v0, u1, v1) in pixels of `shot`."""
        self.ref, self.box = shot, np.asarray(box, float)
        self.p = None                                 # position, once measured
        self.quality = 0.0
        self.rays: list = []
        self.slack = 0.10                             # how far off the position may still be (m)

    # --- helpers -------------------------------------------------------------------
    @property
    def _middle(self):
        return (self.box[:2] + self.box[2:]) / 2

    @property
    def size(self):
        """(width, height) as seen from the reference picture, in metres."""
        return (self.box[2:] - self.box[:2]) * self.ref.project(self.p)[1] / self.ref.f

    def _grid(self, grow=1.12):
        """Sample points of the (slightly enlarged, so the outline is included) box, as pixels."""
        half = (self.box[2:] - self.box[:2]) / 2 * grow
        u, v = np.meshgrid(np.linspace(-1, 1, self.SIDE), np.linspace(-1, 1, self.SIDE))
        return np.stack([self._middle[0] + u * half[0], self._middle[1] + v * half[1]], -1)

    @staticmethod
    def _sample(shot, uv):
        m = uv.astype(np.float32)
        return cv2.remap(shot.grey, m[..., 0], m[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float64)

    def _seen_from(self, shot, point, grid):
        """Where the patch's sample points fall in `shot`, if the object is at `point`."""
        n = self.ref.ray(self.ref.project(point)[0])
        H = _homography(self.ref, shot, point, n)
        q = np.concatenate([grid, np.ones(grid.shape[:2] + (1,))], -1) @ H.T
        return q[..., :2] / q[..., 2:]

    @staticmethod
    def _inside(shot, uv):
        h, w = shot.grey.shape
        return ((uv[..., 0] > 0) & (uv[..., 0] < w - 1) & (uv[..., 1] > 0) & (uv[..., 1] < h - 1)).mean()

    # --- distance ------------------------------------------------------------------
    def measure(self, shots, near=0.25, far=6.0) -> bool:
        """Set the position from pictures taken at other known camera positions."""
        o, ray, grid = self.ref.pos, self.ref.ray(self._middle), self._grid()
        patch = self._sample(self.ref, grid)

        def agreement(d):
            s = []
            for shot in shots:
                point = o + d * ray
                if (shot.R @ (point - shot.pos))[2] < 0.05:
                    continue
                uv = self._seen_from(shot, point, grid)
                if self._inside(shot, uv) > 0.9:
                    s.append(_score(patch, self._sample(shot, uv)))
            # From some heights the object may be hidden behind something: judge by the best half+.
            need = max(2, (len(shots) + 1) // 2)
            return float(np.mean(sorted(s)[-max(need, len(s) - 2):])) if len(s) >= need else -1.0
        ds = 1 / np.linspace(1 / far, 1 / near, 220)  # even steps in 1/distance = even pixel steps
        scores = np.array([agreement(d) for d in ds])
        k = int(scores.argmax())
        lo, hi = ds[min(k + 1, len(ds) - 1)], ds[max(k - 1, 0)]
        lo, hi = min(lo, hi), max(lo, hi)
        for _ in range(3):                            # refine around the best
            fine = np.linspace(lo, hi, 11)
            j = int(np.argmax([agreement(d) for d in fine]))
            lo, hi = fine[max(j - 1, 0)], fine[min(j + 1, 10)]
        d = float(np.clip((lo + hi) / 2, near, far))
        self.quality = agreement(d)
        if self.quality < 0.6:
            return False
        self.p = o + d * ray
        self.rays = [(self.ref.pos, ray)]
        return True

    # --- following -----------------------------------------------------------------
    def follow(self, shot: Shot, search: float = 0.12) -> bool:
        """Re-find the patch in a new picture. `search`: how wrong the prediction may be, in metres."""
        mid, depth = shot.project(self.p)
        if depth < 0.1:
            return False
        grid = self._grid()
        patch = self._sample(self.ref, grid)
        uv = self._seen_from(shot, self.p, grid)
        if self._inside(shot, uv) < 0.8:
            return False
        r = search / depth * shot.f
        best = (-1.0, 0.0, 0.0, 1.0)
        for step, span in ((r / 6, 6), (r / 24, 5), (r / 90, 5)):           # coarse to fine
            _, bu, bv, bs = best
            scales = (.9, 1.0, 1.1) if span == 6 else (bs * .97, bs, bs * 1.03)
            for s in scales:
                base = mid + (uv - mid) * s
                for i in range(-span, span + 1):
                    for j in range(-span, span + 1):
                        du, dv = bu + i * step, bv + j * step
                        c = _score(patch, self._sample(shot, base + [du, dv]))
                        if c > best[0]:
                            best = (c, du, dv, s)
        self.quality, du, dv, scale = best
        if self.quality < 0.6:
            return False
        centre = mid + [du, dv]
        # The object is not moving. A match that puts it somewhere else is a wrong match.
        off = np.linalg.norm([du, dv]) / shot.f * depth
        if off > self.slack:
            return False
        self.rays = (self.rays + [(shot.pos, shot.ray(centre))])[-12:]
        self._update_position(shot, centre, depth)
        # Refresh the patch from this picture, so that gradual changes of view stay gradual.
        half = (self.box[2:] - self.box[:2]) / 2 * self.ref.project(self.p)[1] / self.ref.f \
            * shot.f / shot.project(self.p)[1]
        self.ref, self.box = shot, np.concatenate([centre - half, centre + half])
        return True

    def reframe(self, shot: Shot) -> None:
        """Start afresh from this picture, with the box where the known position says it must be."""
        w, h = self.size
        mid, depth = shot.project(self.p)
        half = np.array([w, h]) / 2 * shot.f / depth
        self.ref, self.box = shot, np.concatenate([mid - half, mid + half])

    def _update_position(self, shot, centre, depth) -> None:
        dirs = np.array([n for _, n in self.rays])
        spread = math.degrees(math.acos(np.clip((dirs @ dirs[-1]).min(), -1, 1)))
        if spread > 6:                                # enough sideways movement to fix the distance
            p, err = intersect(self.rays)
            if err < 0.04 and np.linalg.norm(p - self.p) < self.slack:
                self.p = p
                return
        ray = shot.ray(centre)                        # else: keep the distance, correct the direction
        self.p = shot.pos + ray * np.linalg.norm(self.p - shot.pos)
