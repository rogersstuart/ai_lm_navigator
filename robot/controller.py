"""Low-level locomotion: a discrete PURE-PURSUIT follower that drives the robot along a planned
path, updating the map every step and replanning periodically.

This is the "a lower-level system drives there" layer behind the LLM's high-level `goto`. It uses
an ALIGNING/DRIVING state machine with HYSTERESIS so it commits to driving once roughly aimed and
won't flip between turning and moving (which is what caused the left-right weaving). It chases a
look-ahead "carrot" on a string-pulled path and turns by the EXACT bearing error (no fixed-step
overshoot). In sim the primitives are AI2-THOR MoveAhead/Rotate; on the Pi the same carrot+error
maps to a pure-pursuit (v, w) command on a diff-drive base.
"""

from __future__ import annotations

import math


class Follower:
    def __init__(self, controller, sensor, grid, planner, recorder=None, move_step: float = 0.25,
                 look_ahead: float = 0.5, align_gate: float = 20.0, break_gate: float = 40.0,
                 arrive_m: float = 0.9) -> None:
        self.c = controller
        self.sensor = sensor
        self.grid = grid
        self.planner = planner
        self.recorder = recorder
        self.move_step = move_step
        self.look_ahead = look_ahead          # carrot distance (~2x a move step) -> no overshoot
        self.align_gate = align_gate          # enter DRIVING when |err| < this
        self.break_gate = break_gate          # leave DRIVING only when |err| > this (hysteresis)
        self.arrive_m = arrive_m
        self.last_path = None                 # most recent planned path (for debug overlay)

    def _step(self, action, **kw):
        e = (self.recorder.step(self.c, action, **kw) if self.recorder
             else self.c.step(action=action, **kw))
        self.grid.update(self.sensor.read())          # map grows as we move
        return e

    def _turn(self, err):
        """Rotate to face a heading error EXACTLY (one turn, clamped) -- no fixed-step overshoot."""
        return self._step("RotateRight" if err > 0 else "RotateLeft", degrees=min(abs(err), 45.0))

    def goto(self, goal_world, max_actions: int = 80, log: bool = True) -> dict:
        stuck, path, since_replan, state = 0, None, 99, "ALIGN"
        for i in range(max_actions):
            f = self.sensor.read()
            cur = (f.pose.x, f.pose.z)
            dist = math.dist(cur, goal_world)
            if dist <= self.arrive_m:
                if log:
                    print(f"  goto: arrived ({dist:.2f} m) in {i} actions")
                return {"status": "arrived", "actions": i, "dist": dist}

            # Replan only every few steps (chasing a per-step-jittering path makes it weave).
            if path is None or since_replan >= 4:
                path = self.planner.plan(cur, goal_world)
                self.last_path = path
                since_replan = 0
            if not path or len(path) < 2:
                if log:
                    print(f"  goto: no path (dist {dist:.2f} m) after {i} actions")
                return {"status": "no_path", "actions": i, "dist": dist}
            since_replan += 1

            wp = next((p for p in path[1:] if math.dist(cur, p) > self.look_ahead), path[-1])
            dx, dz = wp[0] - cur[0], wp[1] - cur[1]
            err = (math.degrees(math.atan2(dx, dz)) - f.pose.yaw_deg + 180.0) % 360.0 - 180.0

            if state == "ALIGN":
                if abs(err) >= self.align_gate:
                    self._turn(err)
                    continue
                state = "DRIVE"
            if abs(err) > self.break_gate:            # only re-align on a LARGE error (hysteresis)
                state = "ALIGN"
                continue
            e = self._step("MoveAhead")
            if not e.metadata["lastActionSuccess"]:
                stuck += 1
                path = None                           # the map just learned a wall -> replan
                state = "ALIGN"
                self._step("RotateRight", degrees=45.0)
                if stuck >= 6:
                    if log:
                        print(f"  goto: stuck after {i} actions (dist {dist:.2f} m)")
                    return {"status": "stuck", "actions": i, "dist": dist}
                continue
            stuck = 0
        p = self.sensor.read().pose
        return {"status": "timeout", "actions": max_actions,
                "dist": math.dist((p.x, p.z), goal_world)}
