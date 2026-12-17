"""What the robot believes about the room, as one 3D model for people to walk around in: the headset's X-ray (button B).

  seen      every depth picture it took in this job, merged into a solid surface (a volume of sightings: each picture adds
            one where it met something and takes away where it looked through; marching cubes then makes the surface of
            what at least two pictures saw). Only what its map believes too: depth up to its near field, no depth edges
            (robot/mapping.py: _smeared), never mirrors or glass. Coloured by
            how far it is from where the robot is now, red near, blue far, with scan lines every 8 cm of height.
  floor     its floor map as its planner uses it: cyan where its body fits, amber too close to something for its body,
            red blocks where something stands. What it is unsure of is left out, as the planner leaves it out.
  plan      the path it means to drive, and a ring where it thinks it is.

All of it in the robot's OWN coordinates, so where it and the room disagree, the robot is wrong: a depth estimate that
squashes a cabinet, chair legs missing from the map, a position that has drifted. It is built from what the robot has
(its depth pictures, map and plan; agent.show_live hands them over) and reaches neither the robot nor GPT.
quest/render.py draws it, see-through, over the dimmed room.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

import cv2
import numpy as np

RES, HEIGHT = 0.05, 2.6        # m: the volume's cells, and how high it reaches
NEAR, FAR = 0.3, 6.0           # m: the colour scale, red to blue
STRIPE = 0.08                  # m between scan lines
EVERY = 1.0                    # s: the model is made anew at most this often
MOST = 400_000                 # corners in the model at most (quest/render.py: room on the graphics chip)
SAMPLES = 160                  # a depth picture is taken in at about this many points across
LEVEL = 0.95                   # the surface: where at least two pictures saw something

# The colours: one small picture. Left 3/4: near to far; right 1/4: fixed colours. The top rows are a little lighter: the
# scan lines (v counts in STRIPEs, and repeats).
HEAT_END = 192
OPEN, MARGIN, BLOCKED, PLAN, ME = range(5)
FIXED = [(40, 230, 255), (255, 170, 40), (255, 50, 70), (255, 60, 220), (250, 252, 255)]


def texture() -> np.ndarray:
    """The colours as an RGBA picture, 256 x 32 (quest/render.py puts it on the model)."""
    t = np.linspace(0, 1, HEAT_END)
    heat = cv2.applyColorMap((225 - 198 * t).astype(np.uint8).reshape(1, -1), cv2.COLORMAP_TURBO)[0, :, ::-1]
    width = (256 - HEAT_END) // len(FIXED) + 1
    row = np.concatenate([heat, np.repeat(np.uint8(FIXED), width, axis=0)[:256 - HEAT_END]])
    pic = np.repeat(row[None], 32, axis=0).astype(np.float32)
    pic[:3] = pic[:3] * 0.35 + 255 * 0.65         # (the scan lines)
    return np.ascontiguousarray(np.concatenate([pic.astype(np.uint8), np.full((32, 256, 1), 255, np.uint8)], axis=2))


def _fixed(k) -> float:
    width = (256 - HEAT_END) // len(FIXED) + 1
    return (HEAT_END + (k + 0.5) * width) / 256


def _heat(distance) -> np.ndarray:
    t = np.log(np.clip(distance, NEAR, FAR) / NEAR) / math.log(FAR / NEAR)
    return (t * (HEAT_END - 1) + 0.5) / 256


class _Model:
    """Pieces of one mesh, put together: places (x, z, height), normals, texture places, triangles."""

    def __init__(self) -> None:
        self.parts = []

    def add(self, p, n, uv, tri) -> None:
        if len(tri):
            self.parts.append((np.asarray(p, np.float32), np.asarray(n, np.float32), np.asarray(uv, np.float32),
                               np.asarray(tri, np.int64)))

    def boxes(self, lo, hi, u, v=0.5) -> None:
        """Boxes from corners `lo` to `hi` ((N, 3) each), without bottoms."""
        if not len(lo):
            return
        sides = [((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
                 ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
                 ((0, 1, 0), [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)]),
                 ((-1, 0, 0), [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)]),
                 ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)])]
        for normal, corners in sides:
            c = np.array(corners, np.float32)
            p = lo[:, None, :] + c[None] * (hi - lo)[:, None, :]
            k = np.arange(len(lo))[:, None] * 4
            self.add(p.reshape(-1, 3), np.tile(normal, (4 * len(lo), 1)), np.tile((u, v), (4 * len(lo), 1)),
                     (k + [0, 1, 2, 0, 2, 3]).ravel())

    def ribbon(self, points, width, height, u) -> None:
        """A flat band along a line on the floor."""
        q = np.asarray(points, np.float64)
        if len(q) < 2:
            return
        d = np.gradient(q, axis=0)
        side = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * width / 2
        p = np.concatenate([np.c_[q - side, np.full(len(q), height)], np.c_[q + side, np.full(len(q), height)]])
        n, k = len(q), np.arange(len(q) - 1)
        self.add(p, np.tile((0, 0, 1), (2 * n, 1)), np.tile((u, 0.5), (2 * n, 1)),
                 np.stack([k, n + k + 1, k + 1, k, n + k, n + k + 1], 1).ravel())

    def done(self):
        if not self.parts:
            return None
        base = np.cumsum([0] + [len(p[0]) for p in self.parts[:-1]])
        return {"places": np.concatenate([p[0] for p in self.parts]),
                "normals": np.concatenate([p[1] for p in self.parts]),
                "uv": np.concatenate([p[2] for p in self.parts]),
                "triangles": np.concatenate([p[3] + b for p, b in zip(self.parts, base)]).astype(np.uint32)}


class Belief:
    def __init__(self) -> None:
        self._lock, self._wake = threading.Lock(), threading.Event()
        self.clear()
        threading.Thread(target=self._builder, daemon=True, name="what the robot believes").start()

    def clear(self) -> None:
        with self._lock:
            self.grid = self.planner = self.follower = self.pose = None
            self.volume, self.corner = None, None
            self.waiting, self.built, self.version, self.model = deque(maxlen=12), 0.0, 0, None
            self.changed, self.sightings, self.trusted = False, 0, 2.5

    # --- from the robot's thread: cheap ---------------------------------------------------------------
    def add(self, frame, grid, follower=None) -> None:
        """A new depth picture of the robot's, with its map (and what it plans, if it drives)."""
        d = frame.depth
        step = max(1, d.shape[1] // SAMPLES)
        surface = getattr(frame, "surface", None)
        with self._lock:
            if grid is not self.grid:                 # a new job starts with a new map
                self.volume, self.corner, self.model = None, None, None
                self.waiting.clear()
                self.grid, self.sightings = grid, 0
            self.follower = follower
            self.planner = getattr(follower, "planner", None)
            self.pose = frame.pose
            self.trusted = grid.near_field
            self.waiting.append((np.array(d, np.float32), step, frame.intr, frame.pose,
                                 None if surface is None else np.array(surface, bool)))
            self.changed = True
        self._wake.set()

    # --- for the headset ------------------------------------------------------------------------------
    def scene(self):
        """(version, {places, normals, uv, triangles}) of the newest model, or None while there is none."""
        with self._lock:
            return None if self.model is None else (self.version, self.model)

    # --- in its own thread ----------------------------------------------------------------------------
    def _builder(self) -> None:
        while True:
            self._wake.wait(0.5)
            self._wake.clear()
            try:
                self._take_in()
                if self.changed and time.monotonic() - self.built >= EVERY:
                    self._build()
            except Exception:                         # (never in anybody's way; the next picture tries again)
                import traceback
                traceback.print_exc()
                time.sleep(1.0)

    def _take_in(self) -> None:
        while True:
            with self._lock:
                if not self.waiting:
                    return
                depth, step, intr, pose, surface = self.waiting.popleft()
                grid = self.grid
            if grid is None or grid.origin is None:
                continue
            if self.volume is None:
                size = grid.n * grid.res
                self.corner = np.array([grid.origin[0] - size / 2, grid.origin[1] - size / 2, 0.0])
                n = int(round(size / RES))
                self.volume = np.zeros((n, n, int(round(HEIGHT / RES))), np.float32)
            self._sightings(depth, step, intr, pose, surface)

    def _sightings(self, full, step, intr, pose, surface) -> None:
        """Into the volume: +1 where the picture met something (once per cell), less where it looked through."""
        from robot.mapping import _smeared
        ok = np.isfinite(full) & (full > 0.15) & (full < self.trusted) & ~_smeared(full)
        if surface is not None:
            ok &= ~surface                             # (mirrors and glass: what they show is not there)
        d, ok = full[::step, ::step], ok[::step, ::step]
        H, W = d.shape
        v, u = np.mgrid[0:H, 0:W]
        u, v, dd = u[ok] * step + step / 2, v[ok] * step + step / 2, d[ok]
        xc, yc = (u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy
        th, ph = math.radians(pose.yaw_deg), math.radians(pose.pitch_deg)
        st, ct, sp, cp = math.sin(th), math.cos(th), math.sin(ph), math.cos(ph)
        # Per metre of depth, as robot/mapping.py: OccupancyGrid.update has it; here as (x, z, height).
        ray = np.stack([st * cp + xc * ct - yc * sp * st, ct * cp - xc * st - yc * sp * ct, -sp - yc * cp], 1)
        eye = np.array([pose.x, pose.z, pose.cam_height])
        shape = np.array(self.volume.shape)
        flat = self.volume.reshape(-1)

        def cells(p):
            i = np.floor((p - self.corner) / RES).astype(np.int64)
            inside = np.all((i >= 0) & (i < shape), axis=1)
            return np.ravel_multi_index(i[inside].T, shape), inside
        # Looked through: fade what is in front of what it saw (a chair that was moved goes away after a few looks).
        for t in (0.3, 0.5, 0.65, 0.78, 0.88):
            keep = dd * t < dd - 0.12
            k, _ = cells(eye + ray[keep] * (dd[keep] * t)[:, None])
            flat[k] = np.maximum(flat[k] - 1.0, 0)
        k, _ = cells(eye + ray * dd[:, None])
        flat[np.unique(k)] += 1.0                      # (one picture is one sighting, however many of its points land there)
        np.minimum(flat, 20, out=flat)
        self.sightings += 1

    def _build(self) -> None:
        from scipy.ndimage import gaussian_filter
        from skimage.measure import marching_cubes
        with self._lock:
            self.changed = False
            grid, planner, follower, pose = self.grid, self.planner, self.follower, self.pose
        if grid is None or pose is None:
            return
        model = _Model()
        eye = np.array([pose.x, pose.z, pose.cam_height])
        vol = self.volume
        nz = np.argwhere(vol > 0.5) if vol is not None else ()
        if len(nz):
            lo, hi = np.maximum(nz.min(0) - 2, 0), np.minimum(nz.max(0) + 3, vol.shape)
            # Smoothed a little: a surface seen by one picture peaks at about 0.55 after this, by two at 1.1.
            field = gaussian_filter(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 0.7)
            if field.max() > LEVEL and min(field.shape) >= 2:
                for step in (1, 2, 3):
                    p, tri, nrm, _ = marching_cubes(field, LEVEL, step_size=step)
                    if len(p) <= MOST * 0.8:
                        break
                p = self.corner + (p + lo) * RES
                uv = np.stack([_heat(np.linalg.norm(p - eye, axis=1)), p[:, 2] / STRIPE], 1)
                model.add(p, nrm, uv, tri.ravel())      # (normals point out of what was seen)
        self._floor(model, grid, planner)
        path = getattr(follower, "last_path", None)
        if path:
            model.ribbon([(pose.x, pose.z)] + [tuple(q) for q in path[1:]], 0.05, 0.03, _fixed(PLAN))
        a = np.linspace(0, 2 * math.pi, 49)
        model.ribbon(np.c_[pose.x + 0.22 * np.cos(a), pose.z + 0.22 * np.sin(a)], 0.03, 0.025, _fixed(ME))
        t = math.radians(pose.yaw_deg)
        model.ribbon([(pose.x, pose.z), (pose.x + 0.4 * math.sin(t), pose.z + 0.4 * math.cos(t))], 0.03, 0.025, _fixed(ME))
        built = model.done()
        with self._lock:
            if grid is self.grid:
                self.model, self.version, self.built = built, self.version + 1, time.monotonic()

    @staticmethod
    def _floor(model, grid, planner) -> None:
        """The floor map as the planner sees it: open (its body fits), too close (only the margin for its body), blocked."""
        if grid.origin is None:
            return
        p = grid.prob()
        blocked = p > grid.occ_thr
        if planner is not None:
            near, unsure = planner._layers()
        else:
            near, unsure = blocked, (p >= grid.free_thr) & (p <= grid.occ_thr)
        kinds = {OPEN: ~near & ~unsure, MARGIN: near & ~blocked & ~unsure, BLOCKED: blocked}
        half, gap = grid.res / 2, grid.res * 0.08
        for kind, where in kinds.items():
            r, c = np.nonzero(where)
            if not len(r):
                continue
            x = (c - grid.n / 2 + 0.5) * grid.res + grid.origin[0]
            z = (r - grid.n / 2 + 0.5) * grid.res + grid.origin[1]
            top = {OPEN: 0.012, MARGIN: 0.016, BLOCKED: 0.3}[kind]
            lo = np.c_[x - half + gap, z - half + gap, np.zeros_like(x)]
            hi = np.c_[x + half - gap, z + half - gap, np.full_like(x, top)]
            model.boxes(lo, hi, _fixed(kind))
