"""Low-level locomotion: a discrete PURE-PURSUIT follower that drives the robot along a planned
path, updating the map every step and replanning periodically.

This is the "a lower-level system drives there" layer behind the LLM's high-level `goto`. It uses
an ALIGNING/DRIVING state machine with HYSTERESIS so it commits to driving once roughly aimed and
won't flip between turning and moving (which is what caused the left-right weaving). It chases a
look-ahead waypoint on a string-pulled path and turns by the EXACT bearing error (no fixed-step
overshoot). In sim the primitives are AI2-THOR MoveAhead/Rotate; on the Pi the same carrot+error
maps to a pure-pursuit (v, w) command on a diff-drive base.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np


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

    def _in_the_way(self, cur, yaw_deg, step, body=0.2, spare=0.03) -> bool:
        """Is anything on the map in the strip the body would sweep through on this step?"""
        if self.grid.origin is None:
            return False
        a = math.radians(yaw_deg)
        ahead, right = (math.sin(a), math.cos(a)), (math.cos(a), -math.sin(a))
        occupied = self.grid.prob() > self.planner.occ_thresh
        for f in np.arange(body, step + body + spare, 0.025):
            for s in np.arange(-body, body + 0.001, 0.05):
                gx, gz = self.grid.world_to_cell(cur[0] + f * ahead[0] + s * right[0], cur[1] + f * ahead[1] + s * right[1])
                if 0 <= gx < self.grid.n and 0 <= gz < self.grid.n and occupied[gz, gx]:
                    return True
        return False

    def _turn(self, err):
        """Rotate to face a heading error EXACTLY (one turn, clamped) -- no fixed-step overshoot."""
        return self._step("RotateRight" if err > 0 else "RotateLeft", degrees=min(abs(err), 45.0))

    def goto(self, goal_world, max_actions: int = 80, log: bool = True,
             arrive_m: float | None = None, beside=False, max_travel: float = math.inf,
             spot_tol: float = 0.25, avoid=(), floor=False, side=None) -> dict:
        """Drive to a spot on the floor. With `beside`, or when the goal turns out to be ON an
        obstacle (something on a counter), drive to open floor next to it instead; that standing
        spot is re-chosen at every replan, because the first one is picked before the counter has
        been properly seen. `beside` may be (near, far, ideal): how far to stand from the object.
        Stops with status "timeout" after `max_travel` metres, so the caller can look again.
        `spot_tol`: how exactly to stand on the chosen spot (grabbing needs it tighter).
        `floor`: the goal is a spot to stand ON, so get as near as possible, and it only counts as
        "arrived" within `arrive_m` + 10 cm of it. `side`: fn((x, z)) -> how many metres of
        detour it is worth NOT to stand there (inf = never). `avoid`: places beside the object that have already been tried in vain."""
        arrive_m = self.arrive_m if arrive_m is None else arrive_m
        rest = getattr(self.c, "HEAD_TILT", None)
        if rest is not None and hasattr(self.sensor, "tilt") and self.sensor.tilt() != rest:
            # Drive with the head where it rests (level): tilted down, the map gets twice the phantom obstacles.
            down = rest - self.sensor.tilt()
            self._step("LookDown" if down > 0 else "LookUp", degrees=abs(down))
        stuck, path, since_replan, state, wi = 0, None, 99, "ALIGN", 1
        spot, travelled = None, 0.0
        for i in range(max_actions):
            f = self.sensor.read()
            cur = (f.pose.x, f.pose.z)
            dist = math.dist(cur, goal_world)
            if dist <= arrive_m or (spot is not None and math.dist(cur, spot) <= (0.1 if floor else spot_tol)):
                if log:
                    print(f"  goto: arrived ({dist:.2f} m) in {i} actions")
                there = not floor or dist <= arrive_m + 0.1
                return {"status": "arrived" if there else "no_path", "actions": i, "dist": dist}

            # Replan only every few steps (chasing a per-step-jittering path makes it weave).
            if path is None or since_replan >= 4:
                spot = None
                if floor and self.planner.is_blocked(goal_world):
                    spot = self.planner.standing_spot(cur, goal_world, 0.0, 0.15, 0.0) \
                        or self.planner.standing_spot(cur, goal_world, 0.0, 0.45, 0.0)
                    if spot is None:
                        return {"status": "no_path", "actions": i, "dist": dist}
                elif beside or (not floor and self.planner.is_blocked(goal_world)):
                    spot = self.planner.standing_spot(
                        cur, goal_world, *(beside if isinstance(beside, tuple) else ()), avoid=avoid, side=side)
                    if spot is None:                  # never detour through the unknown for an object
                        return {"status": "no_path", "actions": i, "dist": dist}
                path = self.planner.plan(cur, spot or goal_world)
                self.last_path = path
                since_replan = 0
                wi = 1
            if not path or len(path) < 2:
                if log:
                    print(f"  goto: no path (dist {dist:.2f} m) after {i} actions")
                return {"status": "no_path", "actions": i, "dist": dist}
            since_replan += 1

            # Move on to the next waypoint once near this one, but only if the way to it is CLEAR:
            # skipping a close corner waypoint blindly steers straight through the corner.
            if wi < len(path) - 1 and math.dist(cur, path[wi]) <= self.look_ahead:
                blocked, _ = self.planner._layers()
                while wi < len(path) - 1 and (
                        math.dist(cur, path[wi]) <= self.move_step / 2
                        or (math.dist(cur, path[wi]) <= self.look_ahead
                            and self.planner._los(cur, path[wi + 1], blocked))):
                    wi += 1
            wp = path[wi]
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
            # The last step only as long as there is way left. (Always 25 cm, it went past a spot it had to reach to
            # 6 cm, turned round, went past it again ...: several full turns for one grab.)
            step = self.move_step if wi < len(path) - 1 else min(self.move_step, max(0.03, math.dist(cur, wp)))
            if self._in_the_way(cur, f.pose.yaw_deg, step):
                if since_replan > 1:
                    # Something has turned up on the way since the last plan (the low sensors see a potato 1 m ahead):
                    # plan again now, not 4 steps later after bumping into it.
                    path = None
                    continue
                if abs(err) > 3.0:
                    # The plan goes round it, but up to 20 degrees off the path it would still clip it: face the path.
                    self._turn(err)
                    continue
            e = self._step("MoveAhead", moveMagnitude=step)
            if not e.metadata["lastActionSuccess"]:
                stuck += 1
                # Remember the contact, or we'd replan into it. The bumper stops the robot where it touched, not where
                # the step began.
                x, z, yaw = self.sensor.pose_now()
                turn = {"left": -60.0, "right": 60.0}.get(e.metadata.get("bumper"), 0.0)     # (which switch)
                self.grid.mark_bump(replace(f.pose, x=x, z=z, yaw_deg=yaw + turn), reach_m=0.25)
                path = None
                state = "ALIGN"
                if stuck >= 6:
                    if log:
                        print(f"  goto: stuck after {i} actions (dist {dist:.2f} m)")
                    return {"status": "stuck", "actions": i, "dist": dist}
                if e.metadata.get("bumper") is not None:
                    # Back off a little first, as robots with a bumper do: touching an egg beside it, the next plan
                    # went the same way and grazed it again, six times.
                    self._step("MoveBack", moveMagnitude=0.08)
                continue
            stuck = 0
            travelled += step
            if travelled >= max_travel:
                return {"status": "timeout", "actions": i + 1, "dist": dist}
        p = self.sensor.read().pose
        return {"status": "timeout", "actions": max_actions,
                "dist": math.dist((p.x, p.z), goal_world)}
