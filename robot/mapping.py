"""Top-down log-odds occupancy grid built from back-projected depth.

Ported in spirit from ai_lm_simulator's occupancy/mapping layer, but fed by a depth camera
instead of lidar. Only depth points within an obstacle HEIGHT BAND become "occupied"; floor
returns mark "free". The grid is honest: it contains only what the camera has actually seen.

Coordinate frames (the bug-prone part -- verify with map_demo.py before trusting it):
  Camera (OpenCV): X right, Y down, Z forward.
  World (Unity):   X right, Y up,   Z forward; yaw about +Y, heading = (sin yaw, cos yaw).
At yaw=0, pitch=0 the camera looks along world +Z, so:
  Z_c(forward) -> +Z,  X_c(right) -> +X,  Y_c(down) -> -Y.
Pitch (cameraHorizon, + = looking down) tilts the camera basis about its right axis.
"""

from __future__ import annotations

import math

import numpy as np


def _smeared(d: np.ndarray, max_step: float = 0.025, max_bend: float = 0.03) -> np.ndarray:
    """Pixels on a depth EDGE, e.g. between a near countertop and the floor far behind it. A depth
    network blurs across such edges, inventing in-between points that hang in mid-air and wall off
    the open floor behind every counter.

    Steep depth alone doesn't mean an edge: a wall seen along its length is steep too. But on any
    FLAT surface, at any angle, 1/depth is a straight line across the image, and at an edge it
    bends. So an edge is steep (> max_step per pixel, at 640 px) and bent."""
    h = d.shape[0]
    step, k = max_step * 640.0 / h, max(1, round(4 * h / 640))
    bad = np.zeros(d.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for a, out in ((d, bad), (d.T, bad.T)):      # down the columns, then along the rows
            inv = 1.0 / a
            jump = np.abs(np.diff(a, axis=0)) > step * np.minimum(a[1:], a[:-1])
            steep = np.zeros(a.shape, dtype=bool)
            steep[1:] |= jump
            steep[:-1] |= jump
            bend = np.zeros(a.shape, dtype=bool)
            bend[k:-k] = np.abs(inv[2 * k:] + inv[:-2 * k] - 2 * inv[k:-k]) > max_bend * inv[k:-k]
            near = bend.copy()                       # the middle of a symmetric smear is straight:
            for n in range(1, k + 1):                # let the bends on both sides cover it
                near[n:] |= bend[:-n]
                near[:-n] |= bend[n:]
            edge = steep & near
            out |= edge
            for n in (1, 2):                         # and a small safety margin
                out[n:] |= edge[:-n]
                out[:-n] |= edge[n:]
    return bad


class OccupancyGrid:
    def __init__(self, size_m: float = 12.0, res_m: float = 0.05, max_range: float = 5.0,
                 obstacle_lo: float = 0.20, obstacle_hi: float = 1.80,
                 ray_samples: int = 48, max_rays: int = 6000) -> None:
        self.res = res_m
        self.n = int(round(size_m / res_m))
        self.max_range = max_range
        # Monocular depth is only trustworthy up close; beyond near_field leave cells UNKNOWN
        # rather than writing far phantom walls the planner then routes through.
        self.near_field = min(2.5, max_range)
        self.lo, self.hi = obstacle_lo, obstacle_hi
        # L_OCC << threshold so it takes ~3 corroborating views to declare a wall -- denoises
        # imperfect (neural) depth and resists view-dependent reflection flicker. Free erodes a hair
        # faster so a transient phantom wall gets carved out. Free space is ray-traced (see update).
        self.L_OCC, self.L_FREE, self.CLAMP = 0.35, -0.45, 8.0
        self.decay = 0.92                  # pull in-view log-odds toward 0 each frame (phantoms fade)
        self.free_thr, self.occ_thr = 0.35, 0.65          # prob thresholds for free / occupied
        self.ray_samples = ray_samples      # free-space samples per beam (agent -> hit)
        self.max_rays = max_rays            # cap beams/frame for speed (subsampled)
        self.recog_range = 2.5              # range within which a small object is recognizable (m)
        self.log = np.zeros((self.n, self.n), dtype=np.float32)  # log-odds; 0 = unknown
        # What the low distance sensors on the base say (log-odds too): things on the floor, under the cameras' band.
        # Kept apart, so that they can add obstacles but never clear what the cameras saw higher up.
        self.low = np.zeros((self.n, self.n), dtype=np.float32)
        self.observed = np.zeros((self.n, self.n), dtype=bool)   # cells looked at from <recog_range
        self.origin: tuple[float, float] | None = None  # world (x,z) mapped to grid centre
        self.last_pose = None

    # --- world <-> grid -------------------------------------------------------
    def _cells(self, wx: np.ndarray, wz: np.ndarray):
        gx = np.floor((wx - self.origin[0]) / self.res + self.n / 2).astype(np.int32)
        gz = np.floor((wz - self.origin[1]) / self.res + self.n / 2).astype(np.int32)
        return gx, gz

    def world_to_cell(self, wx: float, wz: float) -> tuple[int, int]:
        gx, gz = self._cells(np.array([wx]), np.array([wz]))
        return int(gx[0]), int(gz[0])

    def cell_to_world(self, gx: int, gz: int) -> tuple[float, float]:
        wx = (gx - self.n / 2 + 0.5) * self.res + self.origin[0]
        wz = (gz - self.n / 2 + 0.5) * self.res + self.origin[1]
        return wx, wz

    # --- update ---------------------------------------------------------------
    def update(self, frame) -> None:
        d = frame.depth
        H, W = d.shape
        intr, pose = frame.intr, frame.pose
        if self.origin is None:
            self.origin = (pose.x, pose.z)
        self.last_pose = pose
        if getattr(frame, "low", None):
            self.add_low(pose, frame.low)

        us, vs = np.meshgrid(np.arange(W), np.arange(H))
        surface = getattr(frame, "surface", None)         # reflective-surface pixels (mirror/glass)
        valid = (d > 0.1) & (d < self.near_field)          # trust only near-field depth
        if getattr(frame, "conf", None) is not None:      # reject reflective/untrusted pixels
            valid = valid & frame.conf.astype(bool)
        valid = valid & ~_smeared(d)                       # ghost walls at depth edges
        if surface is not None:                            # never back-project THROUGH a mirror
            valid = valid & ~surface.astype(bool)
        u = us[valid].astype(np.float32)
        v = vs[valid].astype(np.float32)
        dd = d[valid].astype(np.float32)

        # camera-space (OpenCV: x right, y down, z forward)
        xc = (u - intr.cx) / intr.fx * dd
        yc = (v - intr.cy) / intr.fy * dd
        zc = dd

        th = math.radians(pose.yaw_deg)
        ph = math.radians(pose.pitch_deg)
        st, ct, sp, cp = math.sin(th), math.cos(th), math.sin(ph), math.cos(ph)
        # World basis vectors for the camera axes (derived in the module docstring frame):
        Fx, Fy, Fz = st * cp, -sp, ct * cp          # camera +Z (forward), pitched down
        Rx, Ry, Rz = ct, 0.0, -st                   # camera +X (right), on the ground plane
        Dx, Dy, Dz = -sp * st, -cp, -sp * ct        # camera +Y (down)

        wx = pose.x + zc * Fx + xc * Rx + yc * Dx
        wy = pose.cam_height + zc * Fy + xc * Ry + yc * Dy
        wz = pose.z + zc * Fz + xc * Rz + yc * Dz

        gx, gz = self._cells(wx, wz)
        inb = (gx >= 0) & (gx < self.n) & (gz >= 0) & (gz < self.n)
        gx, gz, wy = gx[inb], gz[inb], wy[inb]
        n = self.n

        obstacle = (wy > self.lo) & (wy < self.hi)
        floor = wy <= self.lo  # returns at/below the band are traversable ground -> free
        mappable = wy < self.hi   # floor + obstacle band; ceiling (>= hi) never carves free space

        # Occupied: one vote per obstacle cell this frame (dedup so a single beam can't stack).
        occ_lin = np.unique(gz[obstacle].astype(np.int64) * n + gx[obstacle])

        # Free: ray-trace from the agent cell toward every measured point and mark traversed
        # cells free (inverse sensor model). This carves open corridors and erodes the false
        # obstacles noisy monocular depth sprinkles around -- a stray pixel can no longer wall
        # off the map. Endpoints are limited to non-ceiling returns so a reflected "sky" can't
        # punch free space through a wall. Beams are subsampled for speed; samples stop short.
        agx, agz = self.world_to_cell(self.last_pose.x, self.last_pose.z)
        mgx, mgz = gx[mappable], gz[mappable]
        k = mgx.size
        if k > self.max_rays:
            sel = np.random.choice(k, self.max_rays, replace=False)
            ex, ez = mgx[sel], mgz[sel]
        else:
            ex, ez = mgx, mgz
        t = np.linspace(0.0, 0.92, self.ray_samples)[None, :]
        sx = np.round(agx + (ex[:, None] - agx) * t).astype(np.int64)
        sz = np.round(agz + (ez[:, None] - agz) * t).astype(np.int64)
        ok = (sx >= 0) & (sx < n) & (sz >= 0) & (sz < n)
        # A ray to something far away passes OVER low things (the camera is 1.6 m up), so it must
        # not clear a known obstacle: that erased chairs, counters and even fresh bump marks, and
        # the robot drove into them again. Only actually seeing floor in a cell clears it.
        passed = sz[ok] * n + sx[ok]
        known_obstacle = math.log(self.occ_thr / (1 - self.occ_thr))
        passed = passed[self.log.reshape(-1)[passed] <= known_obstacle]
        free_lin = np.concatenate([passed, gz[floor].astype(np.int64) * n + gx[floor]])
        free_lin = np.setdiff1d(np.unique(free_lin), occ_lin, assume_unique=True)

        flat = self.log.reshape(-1)
        inview = np.union1d(occ_lin, free_lin)        # cells with evidence this frame
        flat[inview] *= self.decay                    # T2: un-corroborated phantoms fade toward 0
        flat[occ_lin] += self.L_OCC
        flat[free_lin] += self.L_FREE

        # Reflective surfaces -> a sticky WALL at the surface plane, so the planner can't route into
        # the mirror's phantom room (its pixels were already excluded from carving above).
        if surface is not None and surface.any():
            surf_lin = self._surface_wall(surface, d, getattr(frame, "conf", None), intr, pose)
            if surf_lin.size:
                flat[surf_lin] += 2.0 * self.L_OCC
        np.clip(self.log, -self.CLAMP, self.CLAMP, out=self.log)

        # Coverage: a free cell counts as OBSERVED once seen from within recognition range (a small
        # object there could have been recognized) -- not merely mapped at long range.
        agx, agz = self.world_to_cell(self.last_pose.x, self.last_pose.z)
        rc = self.recog_range / self.res
        fz, fx = free_lin // n, free_lin % n
        near = (fz - agz) ** 2 + (fx - agx) ** 2 < rc * rc
        self.observed.reshape(-1)[free_lin[near]] = True

    LOW_HIT, LOW_FREE, LOW_CLAMP = 1.0, -0.6, 4.0
    FLOOR_Z, CLEAR_Z, LOW_RANGE = 0.025, 0.045, 1.5

    def add_low(self, pose, readings) -> None:
        """The low distance sensors (`readings`: [(place, zone directions, metres, half a zone's width in radians)] in
        the robot's frame: right, forward, up). A zone reports the closest thing in its cone; if that is about where
        the cone's lowest edge meets the floor, it is the floor, if nearer something stands there. Cleared counts only
        what the lowest edge passed lower than 4.5 cm: higher up it proves nothing about an egg under it."""
        th = math.radians(pose.yaw_deg)
        st, ct = math.sin(th), math.cos(th)
        hits, clear = [], []
        for place, dirs, dist, half in readings:
            ok = np.isfinite(dist)
            if not ok.any():
                continue
            place, dirs, dist = np.asarray(place, float), np.asarray(dirs)[ok], np.asarray(dist)[ok]
            low_edge = np.arcsin(np.clip(dirs[:, 2], -1, 1)) - half          # elevation of the cone's lowest edge
            down = np.maximum(-np.sin(low_edge), 1e-6)
            floor_at = np.where(low_edge < 0, place[2] / down, np.inf)
            with np.errstate(invalid="ignore"):
                floor = dist >= floor_at - np.maximum(0.02, 0.06 * floor_at)
            flat = dirs[:, :2] / np.maximum(np.linalg.norm(dirs[:, :2], axis=1, keepdims=True), 1e-6)
            t = np.arange(0.0, 2.0, 0.025)[None, :]
            ahead = np.minimum(dist - 0.04, floor_at)[:, None]           # (stop short of what it met)
            under = (place[2] - t * np.sin(-low_edge)[:, None] < self.CLEAR_Z) & (t <= ahead)
            p = place[:2][None, None, :] + t[..., None] * np.cos(low_edge)[:, None, None] * flat[:, None, :]
            clear.append(p[under])
            end = place[:2][None, :] + dist[:, None] * flat * np.cos(np.arcsin(np.clip(dirs[:, 2], -1, 1)))[:, None]
            high = place[2] + dist * dirs[:, 2]
            clear.append(end[floor])
            # (Beyond 1.5 m a zone is 15 cm wide and the cameras see as much: one in six such cells was 20 cm off.)
            hits.append(end[~floor & (high < self.hi) & (dist < self.LOW_RANGE)])

        def cells(p):
            p = np.concatenate(p) if p else np.zeros((0, 2))
            gx, gz = self._cells(pose.x + p[:, 0] * ct + p[:, 1] * st, pose.z - p[:, 0] * st + p[:, 1] * ct)
            inb = (gx >= 0) & (gx < self.n) & (gz >= 0) & (gz < self.n)
            return np.unique(gz[inb].astype(np.int64) * self.n + gx[inb])
        hit, free = cells(hits), cells(clear)
        free = np.setdiff1d(free, hit, assume_unique=True)
        flat_low = self.low.reshape(-1)
        flat_low[hit] += self.LOW_HIT
        flat_low[free] += self.LOW_FREE
        np.clip(self.low, -self.LOW_CLAMP, self.LOW_CLAMP, out=self.low)

    def mark_bump(self, pose, reach_m: float = 0.3) -> None:
        """Record a contact just ahead of the robot as an obstacle (a bump sensor: catches glass,
        table edges and other things depth misses). Later views can still clear it."""
        th = math.radians(pose.yaw_deg)
        s, c = math.sin(th), math.cos(th)
        for side in np.arange(-0.15, 0.151, self.res):       # the whole bumper, not one cell: else
            gx, gz = self.world_to_cell(pose.x + reach_m * s + side * c,      # the next plan just
                                        pose.z + reach_m * c - side * s)      # shifts 5 cm and hits
            if 0 <= gx < self.n and 0 <= gz < self.n:                         # the same thing again
                self.log[gz, gx] = max(self.log[gz, gx], 3.0)

    def _surface_wall(self, surface, depth, conf, intr, pose):
        """Linear cells for a reflective surface, placed at the distance of the surrounding REAL
        geometry (the mirror frame / wall has valid depth even where the reflective interior does
        not), spanning the surface's angular width. Used to wall off mirrors/windows/glass."""
        from robot.geometry import pixel_to_world
        H, W = surface.shape
        ys, xs = np.where(surface)
        if xs.size == 0:
            return np.array([], dtype=np.int64)
        u0, u1, v0, v1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        pad = 10
        band = depth[max(0, v0 - pad):v1 + pad + 1, max(0, u0 - pad):u1 + pad + 1]
        bsurf = surface[max(0, v0 - pad):v1 + pad + 1, max(0, u0 - pad):u1 + pad + 1]
        good = (band > 0.1) & (band < self.near_field) & np.isfinite(band) & ~bsurf.astype(bool)
        if conf is not None:
            good = good & conf[max(0, v0 - pad):v1 + pad + 1, max(0, u0 - pad):u1 + pad + 1].astype(bool)
        if good.sum() < 10:
            return np.array([], dtype=np.int64)
        dist = float(np.median(band[good]))               # distance to surrounding real geometry
        vmid = (v0 + v1) // 2
        cells = []
        for u in range(u0, u1 + 1, 3):                    # wall across the surface's angular span
            wx, _, wz = pixel_to_world(float(u), float(vmid), dist, pose, intr)
            gx, gz = self.world_to_cell(wx, wz)
            if 0 <= gx < self.n and 0 <= gz < self.n:
                cells.append(gz * self.n + gx)
        return np.unique(np.array(cells, dtype=np.int64)) if cells else np.array([], dtype=np.int64)

    # --- queries / viz --------------------------------------------------------
    def prob(self) -> np.ndarray:
        """Occupancy probability in [0,1] (0.5 = unknown). An obstacle in either layer is one; the low sensors alone
        never make a cell free (they see nothing higher up)."""
        return 1.0 - 1.0 / (1.0 + np.exp(np.maximum(self.log, np.where(self.low > 0, self.low, -np.inf))))

    def nearest_frontier(self, from_xz):
        """World (x,z) of the nearest FREE cell adjacent to UNKNOWN space -- the edge of the
        explored region, i.e. where to go to discover more. Returns None if nothing to explore."""
        if self.origin is None:
            return None
        p = self.prob()
        free = p < 0.35
        unknown = (p >= 0.35) & (p <= 0.65)
        fr = np.zeros_like(free)                 # free cells touching unknown (4-neighbour)
        fr[1:, :] |= free[1:, :] & unknown[:-1, :]
        fr[:-1, :] |= free[:-1, :] & unknown[1:, :]
        fr[:, 1:] |= free[:, 1:] & unknown[:, :-1]
        fr[:, :-1] |= free[:, :-1] & unknown[:, 1:]
        idx = np.argwhere(fr)                    # rows of (gz, gx)
        if idx.size == 0:
            return None
        agx, agz = self.world_to_cell(*from_xz)
        d2 = (idx[:, 0] - agz) ** 2 + (idx[:, 1] - agx) ** 2
        gz, gx = idx[int(d2.argmin())]
        return self.cell_to_world(int(gx), int(gz))

    def coverage(self) -> float:
        """Fraction of currently-free cells that have been OBSERVED (looked at up close)."""
        free = self.prob() < self.free_thr
        tot = int(free.sum())
        return float((self.observed & free).sum()) / tot if tot else 0.0

    def _frontier_mask(self):
        p = self.prob()
        free = p < self.free_thr
        unknown = (p >= self.free_thr) & (p <= self.occ_thr)
        fr = np.zeros_like(free)
        fr[1:, :] |= free[1:, :] & unknown[:-1, :]
        fr[:-1, :] |= free[:-1, :] & unknown[1:, :]
        fr[:, 1:] |= free[:, 1:] & unknown[:, :-1]
        fr[:, :-1] |= free[:, :-1] & unknown[:, 1:]
        return fr

    def frontier_clusters(self, min_size: int = 4):
        """Places to explore: the frontier (free cells bordering unknown) split into ~1 m pieces.
        Returns (world_xz, size) sorted largest-first -- size is an information-gain proxy.

        Each goal is an actual frontier cell. A whole component's centroid is NOT usable: after a
        360 scan the frontier is one ring around the robot, whose centroid is the robot itself, so
        'explore' drove nowhere."""
        if self.origin is None:
            return []
        fr = self._frontier_mask()
        cells = {(int(r), int(c)) for r, c in np.argwhere(fr)}
        seen, clusters = set(), []
        for cell in cells:
            if cell in seen:
                continue
            stack, comp = [cell], []
            seen.add(cell)
            while stack:                              # 8-connected flood fill over frontier cells
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nb = (cr + dr, cc + dc)
                        if nb in cells and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
            if len(comp) < min_size:
                continue
            tile = max(1, int(round(1.0 / self.res)))
            r0, c0 = min(r for r, _ in comp), min(c for _, c in comp)
            pieces: dict = {}
            for r, c in comp:
                pieces.setdefault(((r - r0) // tile, (c - c0) // tile), []).append((r, c))
            for piece in pieces.values():
                if len(piece) < min_size and len(pieces) > 1:
                    continue                          # sliver at a tile edge
                mr = sum(r for r, _ in piece) / len(piece)
                mc = sum(c for _, c in piece) / len(piece)
                gz, gx = min(piece, key=lambda rc: (rc[0] - mr) ** 2 + (rc[1] - mc) ** 2)
                clusters.append((self.cell_to_world(gx, gz), len(piece)))
        clusters.sort(key=lambda x: -x[1])
        return clusters

    def to_image(self) -> np.ndarray:
        """Render the map for visual sanity-checking: grey=unknown, white=free, black=occupied,
        red dot = agent, green tick = heading. Returns (n, n, 3) uint8 (row 0 = +z at top)."""
        p = self.prob()
        img = np.full((self.n, self.n, 3), 128, np.uint8)   # unknown grey
        img[p < 0.35] = (255, 255, 255)                     # free
        img[p > 0.65] = (0, 0, 0)                           # occupied
        if self.last_pose is not None and self.origin is not None:
            ax, az = self.world_to_cell(self.last_pose.x, self.last_pose.z)
            th = math.radians(self.last_pose.yaw_deg)
            hx = int(ax + 6 * math.sin(th)); hz = int(az + 6 * math.cos(th))
            for (cx, cz, col) in [(ax, az, (255, 0, 0)), (hx, hz, (0, 200, 0))]:
                if 0 <= cx < self.n and 0 <= cz < self.n:
                    img[max(0, cz - 1):cz + 2, max(0, cx - 1):cx + 2] = col
        return np.flipud(img)  # flip so +z (forward at yaw 0) points up in the image
