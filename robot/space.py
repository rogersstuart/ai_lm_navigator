"""What stands where around the target: a 3D map the arm plans in.

Several depth pictures are fused into one signed-distance volume (TSDF fusion, the KinectFusion method):
each voxel remembers whether the pictures saw THROUGH it or saw a surface there, so one noisy picture is
outvoted. From that comes a distance field: for any point, how far the nearest obstacle is. The arm is
covered with balls (robot/arm.py), so testing a pose is one look-up per ball.

Depth comes from the depth model; its scale is corrected with what is known exactly, the measured place
of the target (robot/track.py). Coordinates are the map's: x, y on the floor, z up.
"""

from __future__ import annotations

import math

import numpy as np

from robot.mapping import _smeared


class Space:
    RES, HALF, LOW, HIGH = 0.018, 0.95, 0.25, 1.65
    BAND = 0.036                                      # surfaces count as this thick

    def __init__(self, centre) -> None:
        self.origin = np.array([centre[0] - self.HALF, centre[1] - self.HALF, self.LOW])
        self.shape = (round(2 * self.HALF / self.RES),) * 2 + (round((self.HIGH - self.LOW) / self.RES),)
        self.sum = np.zeros(self.shape, np.float32)
        self.weight = np.zeros(self.shape, np.float32)
        self._voxels = (self.origin + (np.indices(self.shape).reshape(3, -1).T + 0.5) * self.RES).astype(np.float32)
        self.solid = np.zeros(self.shape, bool)       # occupied for sure, from elsewhere
        self.hidden = np.zeros(self.shape, bool)      # behind a surface in some picture
        self.shadows = False                          # treat what is hidden (and never seen) as occupied?
        self.bumps = np.zeros((0, 3))                 # where the arm was stopped by something
        self.ignore: list = []                        # [(x, y, radius, z0, z1)]: see `around`
        self.guard = None                             # (x, y, radius, z0, z1): an upright cylinder to keep away from
        self._field = self._known = None

    # --- observing ---------------------------------------------------------------------
    def add(self, depth, pos, fwd, up, fov=90.0, weight=1.0, mask=None, trust=None) -> None:
        """Fuse a depth picture in metres. `mask`: pixels to leave out (the robot's own hand); `trust`: how
        reliable each pixel is (0..1)."""
        h, w = depth.shape
        f = w / 2 / math.tan(math.radians(fov) / 2)
        R = np.stack([np.cross(fwd, up), -np.asarray(up), fwd])
        q = (self._voxels - np.float32(pos)) @ np.float32(R.T)
        z = q[:, 2]
        ahead = z > 0.12
        u, v = (np.full(len(z), -1, int) for _ in range(2))
        u[ahead] = (f * q[ahead, 0] / z[ahead] + w / 2).astype(int)
        v[ahead] = (f * q[ahead, 1] / z[ahead] + h / 2).astype(int)
        seen = ahead & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        good = ~_smeared(depth) & (depth > 0.12)
        if mask is not None:
            good &= ~mask
        seen[seen] = good[v[seen], u[seen]]
        gap = np.full(len(z), -np.inf)
        gap[seen] = depth[v[seen], u[seen]] - z[seen]
        near = gap > -self.BAND                       # further behind a surface nothing is known
        self.hidden.reshape(-1)[seen & ~near] = True
        k = np.flatnonzero(near)
        w_new = weight / np.maximum(z[k], 0.4) ** 2   # close pictures are more exact
        if trust is not None:
            # A guess (no texture, no stereo: shiny black plastic) may suggest an obstacle, but it must not
            # declare anything free.
            sure = np.where(seen[k], trust[v[k], u[k]], 0.0)
            w_new = w_new * np.where((gap[k] > self.BAND) & (sure < 0.6), 0.0, np.maximum(sure, 0.05))
        self.sum.reshape(-1)[k] += w_new * np.clip(gap[k] / self.BAND, -1, 1)
        self.weight.reshape(-1)[k] += w_new
        self._field = self._known = None

    def around(self, thing) -> None:
        """Make room for the hand at the target: neither the target itself nor the table right under it are
        obstacles. (The table's height is known exactly; robot/stand.py keeps the fingertips above it.)"""
        x, y = thing.p[:2]
        r = max(thing.width, thing.length or 0) / 2 + 0.025
        self.ignore = [(x, y, r, thing.table - 0.02, thing.table + thing.height + 0.03),
                       (x, y, r + 0.14, thing.table - 0.06, thing.table + 0.022)]
        self._field = None

    def add_floor_map(self, grid, top: float) -> None:
        """What the robot knows from driving: where its floor map shows an obstacle, nothing lower than `top`
        is free. (Standing at a counter, neither camera sees the front of it.)"""
        if grid.origin is None:                       # (nothing seen yet: it knows nothing from driving)
            return
        x = self.origin[0] + (np.arange(self.shape[0]) + 0.5) * self.RES
        y = self.origin[1] + (np.arange(self.shape[1]) + 0.5) * self.RES
        X, Y = np.meshgrid(x, y, indexing="ij")
        col, row = grid._cells(X.ravel(), Y.ravel())
        inside = (row >= 0) & (row < grid.n) & (col >= 0) & (col < grid.n)
        full = np.zeros(X.size, bool)
        full[inside] = grid.prob()[row[inside], col[inside]] > 0.65
        z = self.LOW + (np.arange(self.shape[2]) + 0.5) * self.RES
        # Space nobody has looked into is not free either, down where furniture is.
        self.solid = (full.reshape(X.shape)[:, :, None] | (self.weight == 0)) & (z < top)
        self._field = self._known = None

    def strict(self, shadows: bool) -> None:
        """Count what is hidden behind things as occupied, or only as unknown?"""
        if shadows != self.shadows:
            self.shadows, self._field = shadows, None

    def known(self) -> np.ndarray:
        return (self.weight > 0) | self.solid

    def occupied(self) -> np.ndarray:
        occ = (self.weight > 0) & (self.sum < 0.05 * self.weight) | self.solid
        if self.shadows:                              # the inside of a coffee machine, say
            occ |= self.hidden & (self.weight == 0)
        for x, y, r, z0, z1 in self.ignore:
            i = self._voxels.reshape(*self.shape, 3)
            occ &= ~((np.hypot(i[..., 0] - x, i[..., 1] - y) < r) & (i[..., 2] > z0) & (i[..., 2] < z1))
        if len(self.bumps):
            k, inside = self._index(self.bumps)
            occ[tuple(k[inside].T)] = True
        return occ

    def add_bumps(self, points) -> None:
        """The arm was stopped: something is at (one of) these points, whatever the pictures say."""
        self.bumps = np.vstack([self.bumps, points])
        self._field = None

    # --- asking ------------------------------------------------------------------------------
    def _index(self, p):
        k = np.floor((p - self.origin) / self.RES).astype(int)
        inside = ((k >= 0) & (k < self.shape)).all(-1)
        return np.clip(k, 0, np.array(self.shape) - 1), inside

    def distance(self, p) -> np.ndarray:
        """Metres from each point (..., 3) to the nearest known obstacle (outside the map: 1)."""
        if self._field is None:
            from scipy.ndimage import distance_transform_edt
            occ = self.occupied()
            self._field = (distance_transform_edt(~occ) * self.RES).astype(np.float32) if occ.any() else \
                np.ones(self.shape, np.float32)
        k, inside = self._index(np.asarray(p))
        far = np.where(inside, self._field[k[..., 0], k[..., 1], k[..., 2]] - self.RES / 2, 1.0)
        if self.guard is not None:
            p, (x, y, r, z0, z1) = np.asarray(p), self.guard
            aside, above = np.hypot(p[..., 0] - x, p[..., 1] - y) - r, np.maximum(z0 - p[..., 2], p[..., 2] - z1)
            far = np.minimum(far, np.hypot(np.maximum(aside, 0), np.maximum(above, 0)) + np.minimum(np.maximum(aside, above), 0))
        return far

    def floor_room(self, been=()) -> np.ndarray:
        """(nx, ny): metres from each point of the floor to the nearest thing that stands or sticks out
        anywhere up to the robot's height: can its body be there? `been`: places (x, y) the robot has stood
        on -- nothing else is there, whatever the pictures say."""
        from scipy.ndimage import distance_transform_edt
        seen = (self.weight > 0) & (self.sum < 0.05 * self.weight)
        z = self.LOW + (np.arange(self.shape[2]) + 0.5) * self.RES
        columns = seen[:, :, z < 1.6].sum(2) >= 2     # (one voxel alone is noise)
        x = self.origin[0] + (np.arange(self.shape[0]) + 0.5) * self.RES
        y = self.origin[1] + (np.arange(self.shape[1]) + 0.5) * self.RES
        for bx, by in been:
            columns &= np.hypot(x[:, None] - bx, y[None, :] - by) > 0.21
        return distance_transform_edt(~columns) * self.RES if columns.any() else np.ones(self.shape[:2])

    def unseen(self, p) -> np.ndarray:
        """Which of the points nobody has looked at yet."""
        k, inside = self._index(np.asarray(p))
        if self._known is None:
            self._known = self.known()
        return inside & ~self._known[k[..., 0], k[..., 1], k[..., 2]]

    def height_picture(self, low: float) -> np.ndarray:
        """For people: seen from above; sand = clear down to `low`, red = something taller, grey = unseen."""
        z = self.LOW + (np.arange(self.shape[2]) + 0.5) * self.RES
        above = (z > low) & (z < 1.45)
        tall, seen = self.occupied()[:, :, above].any(2), self.known()[:, :, above].any(2)
        img = np.full(self.shape[:2] + (3,), 120, np.uint8)
        img[seen] = (222, 205, 178)
        img[tall] = (205, 60, 45)
        m = self.shape[0] // 2
        img[m - 1:m + 2, m - 1:m + 2] = (216, 27, 120)
        return np.flipud(img.transpose(1, 0, 2))
