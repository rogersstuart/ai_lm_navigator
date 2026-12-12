"""A* path planner over the occupancy grid.

Honest by construction: it plans over the grid the robot has actually built. Occupied cells
(inflated by the robot radius) are impassable; UNKNOWN cells are passable but penalised, so a
path prefers known-free space yet can still push into the unknown toward a goal (exploration).
When the goal is unreachable or sits inside an obstacle (e.g. a mug on a counter), it returns a
path to the nearest REACHABLE cell instead of failing or snapping across a wall. The path is
string-pulled to long straight segments so the follower drives smoothly (no staircase weaving).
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
        for _ in range(self.rad_cells):              # dilate obstacles by the robot radius
            nxt = infl.copy()
            nxt[1:, :] |= infl[:-1, :]
            nxt[:-1, :] |= infl[1:, :]
            nxt[:, 1:] |= infl[:, :-1]
            nxt[:, :-1] |= infl[:, 1:]
            infl = nxt
        unknown = (p >= self.free_thresh) & (p <= self.occ_thresh)
        return infl, unknown

    def _free_footprint(self, blocked, r, c) -> None:
        """Unblock (in place) where the robot itself stands. Pose drift or stopping beside a wall
        can leave it inside an obstacle's safety margin; with every neighbour blocked it could
        never leave. Real obstacle cells stay blocked, except right under the robot."""
        rad, n = self.rad_cells, self.grid.n
        r0, r1, c0, c1 = max(0, r - rad), min(n, r + rad + 1), max(0, c - rad), min(n, c + rad + 1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        d2 = (rr - r) ** 2 + (cc - c) ** 2
        occ = self.grid.prob()[r0:r1, c0:c1] > self.occ_thresh
        blocked[r0:r1, c0:c1] &= ~((d2 <= 4) | ((d2 <= rad * rad) & ~occ))

    def _los(self, a_world, b_world, blocked) -> bool:
        """True if the straight segment a->b stays clear of blocked cells (line-of-sight)."""
        g = self.grid
        ax, az = g.world_to_cell(*a_world)
        bx, bz = g.world_to_cell(*b_world)
        steps = int(math.hypot(bx - ax, bz - az)) + 1
        for i in range(steps + 1):
            t = i / steps if steps else 0.0
            x = int(round(ax + (bx - ax) * t))
            z = int(round(az + (bz - az) * t))
            if 0 <= z < g.n and 0 <= x < g.n and blocked[z, x]:
                return False
        return True

    def _simplify(self, world, blocked):
        """String-pull: drop intermediate waypoints reachable in a straight line -> long segments."""
        if len(world) <= 2:
            return world
        out, i = [world[0]], 0
        while i < len(world) - 1:
            j = len(world) - 1
            while j > i + 1 and not self._los(world[i], world[j], blocked):
                j -= 1
            out.append(world[j])
            i = j
        return out

    def plan(self, start_world, goal_world):
        """A* from start to goal (world (x,z)). Returns a string-pulled list of world waypoints
        ending at the goal, or at the nearest REACHABLE cell if the goal is blocked/unreachable;
        None only if the start itself is boxed in."""
        g = self.grid
        if g.origin is None:
            return None
        blocked, unknown = self._layers()
        n = g.n
        sgx, sgz = g.world_to_cell(*start_world)
        ggx, ggz = g.world_to_cell(*goal_world)
        if not (0 <= sgx < n and 0 <= sgz < n):
            return None
        start, goal = (sgz, sgx), (ggz, ggx)
        self._free_footprint(blocked, sgz, sgx)

        openq = [(0.0, start)]
        came = {start: None}
        gcost = {start: 0.0}
        best, best_h = start, math.hypot(start[0] - goal[0], start[1] - goal[1])
        reached = False
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == goal:
                reached = True
                break
            cr, cc = cur
            h_cur = math.hypot(cr - goal[0], cc - goal[1])
            if h_cur < best_h:                       # track the closest reachable cell to the goal
                best_h, best = h_cur, cur
            for dr, dc, base in _NEI:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < n and 0 <= nc < n) or blocked[nr, nc]:
                    continue                          # never route through (or snap onto) obstacles
                ng = gcost[cur] + base * (1.0 + (self.unknown_penalty if unknown[nr, nc] else 0.0))
                if (nr, nc) not in gcost or ng < gcost[(nr, nc)]:
                    gcost[(nr, nc)] = ng
                    heapq.heappush(openq, (ng + math.hypot(nr - goal[0], nc - goal[1]), (nr, nc)))
                    came[(nr, nc)] = cur

        target = goal if (reached and goal in came) else best
        if target not in came:
            return None
        cells, node = [], target
        while node is not None:
            cells.append(node)
            node = came[node]
        cells.reverse()
        world = [g.cell_to_world(col, row) for (row, col) in cells]   # (row=gz, col=gx)
        return self._simplify(world, blocked)
