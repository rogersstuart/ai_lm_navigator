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
        self._last_path_len = 0.0     # anti-stuck: forward-progress watchdog
        self._stall = 0
        self._unk_hist: list = []     # unknown-cell history: give up when exploration plateaus
        self._blocked: list = []      # frontier goals navigation couldn't reach (avoid re-chasing)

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
        if any(math.hypot(xz[0] - v[0], xz[1] - v[1]) < tol for v in self.visited):
            return True
        return any(math.hypot(xz[0] - b[0], xz[1] - b[1]) < 1.5 for b in self._blocked)  # unreachable nook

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
        """Look around like a person: face the left edge, then sweep RIGHT across the front 180 deg,
        perceiving each step; only if the target isn't found does the sweep continue around the back
        (net 360). Stops the instant the target comes into view -- no forced full spin."""
        c = self.nav.follower.c
        self.recorder.step(c, "RotateLeft", degrees=90)        # face the left edge of the sweep
        self.perceive(step)
        for _ in range(12):                                    # first 6 = front 180; +6 = back 180
            tv = self.memory.target_view(self.target)
            if tv is not None and tv[2]:
                return True
            self.recorder.step(c, "RotateRight", degrees=30)
            self.perceive(step)
        tv = self.memory.target_view(self.target)
        return tv is not None and tv[2]

    def tick(self, step) -> str:
        """Advance the search one macro-step. Returns 'searching' or 'exhausted'."""
        self._refresh_ranking()
        cur_pose = self.sensor.read().pose
        cur = (cur_pose.x, cur_pose.z)
        blocked, _ = self.planner._layers()

        cands = []   # (score, kind, goto_xz, obj_or_None) -- target approach is owned by the agent
        for e in self.memory.objects:                          # LLM-ranked landmark vantages
            if e.get("searched") or _type_match(e["label"], self.target):
                continue
            if not (e.get("triangulated") or e.get("count", 1) >= 2):
                continue                  # provisional single-view position -> may be a phantom
            w = self._prior(e["label"])
            if w <= 0.3 or self._visited(e["world_xz"]):
                continue
            travel = math.hypot(e["world_xz"][0] - cur[0], e["world_xz"][1] - cur[1]) + 0.5
            cands.append((w / travel, "landmark", self._viewpoint(e["world_xz"], cur, blocked), e))
        for cxz, size in self.grid.frontier_clusters(min_size=10):   # ignore tiny noise frontiers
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
            res = self.nav.navigate_to_pose(goto_xz, max_actions=20)   # bail fast if blocked
            if self.dbg is not None:
                self.dbg["nav"] = res.get("status")
            if res.get("status") != "arrived":           # couldn't reach (e.g. behind a counter)
                self._blocked.append(goto_xz)            # -> don't re-chase this nook
                self.vlog(f"search: {res.get('status')} reaching {kind} -> blacklist")
        self.perceive(step)
        self.visited.append(goto_xz)
        if obj is not None:
            obj["searched"] = True

        self._scan(step)                                       # scan the vantage (may reveal target)

        # Exploration termination: if we've stopped revealing new space over several ticks, the
        # reachable area is mapped -> give up gracefully (an absent target ends 'exhausted').
        p = self.grid.prob()
        unk = int(((p >= self.grid.free_thr) & (p <= self.grid.occ_thr)).sum())
        self._unk_hist.append(unk)
        if len(self._unk_hist) > 6:
            self._unk_hist.pop(0)
            if self._unk_hist[0] - unk < 200:                  # < 200 cells revealed over 6 ticks
                self.vlog("search: exploration plateaued -> exhausted")
                return "exhausted"

        # Anti-stuck: if we haven't physically moved over several ticks, stop (don't loop forever).
        if self.recorder.path_len - self._last_path_len < 0.2:
            self._stall += 1
        else:
            self._stall = 0
        self._last_path_len = self.recorder.path_len
        if self._stall >= 4:
            self.vlog("search: no progress over 4 ticks -> exhausted")
            return "exhausted"
        return "searching"
