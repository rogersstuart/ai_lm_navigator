"""A* path planner over the occupancy grid.

Honest by construction: it plans over the grid the robot has actually built. Occupied cells
(inflated by the robot radius) are impassable; UNKNOWN cells are passable but penalised, so a
path prefers known-free space yet can still push into the unknown toward a goal (exploration).
Mirrors ai_lm_simulator's BFS-over-known-map planner, generalised to a weighted grid.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

_NEI = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421), (-1, 1, 1.41421), (1, -1, 1.41421), (1, 1, 1.41421)]


class Planner:
    def __init__(self, grid, robot_radius_m: float = 0.18, occ_thresh: float = 0.65,
                 free_thresh: float = 0.35, unknown_penalty: float = 1.5) -> None:
        self.grid = grid
        self.rad_cells = max(1, int(math.ceil(robot_radius_m / grid.res)))
        self.occ_thresh = occ_thresh
        self.free_thresh = free_thresh
        self.unknown_penalty = unknown_penalty

    def _layers(self):
        """Return (blocked, unknown) boolean grids indexed [row=gz, col=gx]."""
        p = self.grid.prob()
        occ = p > self.occ_thresh
        infl = occ.copy()
        for _ in range(self.rad_cells):          # dilate obstacles by the robot radius
            nxt = infl.copy()
            nxt[1:, :] |= infl[:-1, :]
            nxt[:-1, :] |= infl[1:, :]
            nxt[:, 1:] |= infl[:, :-1]
            nxt[:, :-1] |= infl[:, 1:]
            infl = nxt
        unknown = (p >= self.free_thresh) & (p <= self.occ_thresh)
        return infl, unknown

    @staticmethod
    def _nearest_free(blocked, cell):
        """If `cell` is blocked, spiral outward to the closest passable cell (so a goal that
        sits inside an obstacle -- e.g. a mug ON a counter -- becomes an adjacent approach)."""
        n = blocked.shape[0]
        r0, c0 = cell
        if not blocked[r0, c0]:
            return cell
        for rad in range(1, n):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    r, c = r0 + dr, c0 + dc
                    if 0 <= r < n and 0 <= c < n and not blocked[r, c]:
                        return (r, c)
        return cell

    def plan(self, start_world, goal_world):
        """A* from start to goal (world (x,z)). Returns a list of world (x,z) waypoints
        [start..goal], or None if unreachable."""
        g = self.grid
        if g.origin is None:
            return None
        blocked, unknown = self._layers()
        n = g.n
        sgx, sgz = g.world_to_cell(*start_world)
        ggx, ggz = g.world_to_cell(*goal_world)
        if not (0 <= sgx < n and 0 <= sgz < n and 0 <= ggx < n and 0 <= ggz < n):
            return None
        start = (sgz, sgx)
        goal = self._nearest_free(blocked, (ggz, ggx))

        openq = [(0.0, start)]
        came: dict = {start: None}
        gcost = {start: 0.0}
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == goal:
                break
            cr, cc = cur
            for dr, dc, base in _NEI:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < n and 0 <= nc < n):
                    continue
                if blocked[nr, nc] and (nr, nc) != goal:
                    continue                          # start may itself be blocked; goal is freed
                step = base * (1.0 + (self.unknown_penalty if unknown[nr, nc] else 0.0))
                ng = gcost[cur] + step
                if (nr, nc) not in gcost or ng < gcost[(nr, nc)]:
                    gcost[(nr, nc)] = ng
                    h = math.hypot(nr - goal[0], nc - goal[1])
                    heapq.heappush(openq, (ng + h, (nr, nc)))
                    came[(nr, nc)] = cur
        if goal not in came:
            return None

        cells = []
        c = goal
        while c is not None:
            cells.append(c)
            c = came[c]
        cells.reverse()
        return [g.cell_to_world(col, row) for (row, col) in cells]   # (row=gz, col=gx)
