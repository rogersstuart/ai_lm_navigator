"""Object-search policy: a small state machine that turns "find the target" into systematic
OBSERVATION coverage, biased by the LLM's semantic priors.

Each tick picks the highest-value observation goal -- a viewpoint on a remembered target, a
vantage around an LLM-ranked landmark (CoffeeMachine/CounterTop/... for a Mug), or a frontier to
expand the map -- drives there, and SCANS. The live-visibility -> approach short-circuit lives in
the agent loop; the Searcher only runs when the target isn't currently in view. The LLM is used
as a RANKER, queried a few times per episode (start + when new landmark types appear), not as a
per-step steerer. Fully portable: every input is the robot's own map / detections / pose.
"""

from __future__ import annotations

import math


def _type_match(label: str, t: str) -> bool:
    a, b = label.lower(), t.lower()
    return a in b or b in a or bool(set(a.split()) & set(b.split()))


class Searcher:
    def __init__(self, grid, planner, navigator, memory, policy, target, recorder, sensor,
                 perceive, vlog=lambda *a: None, dbg=None) -> None:
        self.grid, self.planner, self.nav = grid, planner, navigator
        self.memory, self.policy, self.target = memory, policy, target
        self.recorder, self.sensor, self.perceive, self.vlog = recorder, sensor, perceive, vlog
        self.dbg = dbg                # shared debug-overlay state {status, goal} (or None)
        self.ranked: list = []
        self.explore_types: list = []
        self.seen_types: set = set()
        self.visited: list = []       # world (x,z) of goals already scanned (don't requeue)

    def _refresh_ranking(self):
        """Re-query the LLM ranker only when new landmark types have appeared (cheap)."""
        types = {e["label"] for e in self.memory.objects}
        if self.ranked and not (types - self.seen_types):
            return
        self.seen_types = types
        r = self.policy.rank(self.target, sorted(types))
        self.ranked, self.explore_types = r["ranked"], r["explore"]
        self.vlog(f"search: ranked={self.ranked[:4]} explore={self.explore_types[:3]} "
                  f"| {r['reasoning'][:60]}")

    def _prior(self, label: str) -> float:
        for i, t in enumerate(self.ranked):          # higher for more-likely landmark types
            if _type_match(label, t):
                return 3.0 * (0.7 ** i)
        for t in self.explore_types:
            if _type_match(label, t):
                return 1.5
        return 0.3                                   # known but semantically irrelevant

    def _visited(self, xz, tol=0.7) -> bool:
        return any(math.hypot(xz[0] - v[0], xz[1] - v[1]) < tol for v in self.visited)

    def _viewpoint(self, landmark_xz, cur, blocked):
        """Nearest reachable standoff ~1.1 m from the landmark with clear line-of-sight to it
        (so we observe it instead of standing on top of it)."""
        n = self.grid.n
        best, bestd = None, 1e9
        for k in range(12):
            a = math.radians(k * 30)
            sx, sz = landmark_xz[0] + 1.1 * math.sin(a), landmark_xz[1] + 1.1 * math.cos(a)
            gx, gz = self.grid.world_to_cell(sx, sz)
            if not (0 <= gx < n and 0 <= gz < n) or blocked[gz, gx]:
                continue
            if not self.planner._los((sx, sz), landmark_xz, blocked):
                continue
            d = math.hypot(sx - cur[0], sz - cur[1])
            if d < bestd:
                best, bestd = (sx, sz), d
        return best or landmark_xz

    def _scan(self, step) -> bool:
        """Cheap in-place 360, perceiving each step; stop the instant the target comes into view."""
        for _ in range(12):
            tv = self.memory.target_view(self.target)
            if tv is not None and tv[2]:
                return True
            self.recorder.step(self.nav.follower.c, "RotateRight", degrees=30)
            self.perceive(step)
        tv = self.memory.target_view(self.target)
        return tv is not None and tv[2]

    def tick(self, step) -> str:
        """Advance the search one macro-step. Returns 'searching' or 'exhausted'."""
        self._refresh_ranking()
        cur_pose = self.sensor.read().pose
        cur = (cur_pose.x, cur_pose.z)
        blocked, _ = self.planner._layers()

        cands = []   # (score, kind, goto_xz, obj_or_None)
        tpos = self.memory.find(self.target)
        if tpos is not None:                                   # remembered target -> top priority
            cands.append((1e9, "target", self._viewpoint(tpos, cur, blocked), None))
        for e in self.memory.objects:                          # LLM-ranked landmark vantages
            if e.get("searched") or _type_match(e["label"], self.target):
                continue
            w = self._prior(e["label"])
            if w <= 0.3 or self._visited(e["world_xz"]):
                continue
            travel = math.hypot(e["world_xz"][0] - cur[0], e["world_xz"][1] - cur[1]) + 0.5
            cands.append((w / travel, "landmark", self._viewpoint(e["world_xz"], cur, blocked), e))
        for cxz, size in self.grid.frontier_clusters():        # frontier coverage
            if not self._visited(cxz):
                travel = math.hypot(cxz[0] - cur[0], cxz[1] - cur[1]) + 0.5
                cands.append((size / travel, "frontier", cxz, None))

        if not cands:
            if self.grid.coverage() >= 0.85:
                return "exhausted"
            fr = self.grid.nearest_frontier(cur)               # fall back to any frontier cell
            if fr is None:
                return "exhausted"
            cands.append((1.0, "frontier", fr, None))

        cands.sort(key=lambda x: -x[0])
        _, kind, goto_xz, obj = cands[0]
        self.vlog(f"search: goal={kind} @ ({goto_xz[0]:.1f},{goto_xz[1]:.1f})")
        if self.dbg is not None:
            self.dbg["goal"] = goto_xz
            self.dbg["status"] = f"s{step} EXPLORE {kind}"

        if math.dist(cur, goto_xz) > self.nav.follower.arrive_m:
            self.nav.navigate_to_pose(goto_xz, max_actions=40)
        self.perceive(step)
        self.visited.append(goto_xz)
        if obj is not None:
            obj["searched"] = True

        acquired = self._scan(step)
        if kind == "target" and not acquired:                  # remembered spot scanned, not there
            self.memory.forget(self.target)
        return "searching"
