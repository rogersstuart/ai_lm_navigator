"""Low-level locomotion controller: drive the robot along a planned path using discrete
primitives, updating the map every step and replanning as the world is revealed.

This is the "a lower-level system drives there" layer behind the LLM's high-level `goto`:
the policy says WHERE (an object/point it has seen); this turns it into MoveAhead/Rotate
actions, honours real collisions (lastActionSuccess), and hands control back on arrival,
no-path, or being stuck. In sim the primitives are AI2-THOR actions; on the Pi the same
loop emits motor commands.
"""

from __future__ import annotations

import math


class Follower:
    def __init__(self, controller, sensor, grid, planner, recorder=None, move_step: float = 0.25,
                 turn_step: float = 30.0, arrive_m: float = 0.9) -> None:
        self.c = controller
        self.sensor = sensor
        self.grid = grid
        self.planner = planner
        self.recorder = recorder        # optional robot.runner.Recorder for video capture
        self.move_step = move_step
        self.turn_step = turn_step
        self.arrive_m = arrive_m

    def _step(self, action, **kw):
        e = (self.recorder.step(self.c, action, **kw) if self.recorder
             else self.c.step(action=action, **kw))
        self.grid.update(self.sensor.read())          # map grows as we move
        return e

    def _turn(self, err):
        """Rotate to face a heading error EXACTLY (one turn, clamped) -- no fixed-step overshoot
        that ping-pongs left/right."""
        return self._step("RotateRight" if err > 0 else "RotateLeft", degrees=min(abs(err), 45.0))

    def goto(self, goal_world, max_actions: int = 80, log: bool = True) -> dict:
        stuck, path, since_replan = 0, None, 99
        for i in range(max_actions):
            f = self.sensor.read()
            cur = (f.pose.x, f.pose.z)
            dist = math.dist(cur, goal_world)
            if dist <= self.arrive_m:
                if log:
                    print(f"  goto: arrived ({dist:.2f} m) in {i} actions")
                return {"status": "arrived", "actions": i, "dist": dist}

            # Replan only every few steps (or after a collision), not every step -- chasing a
            # waypoint that jitters on a noisy map is what makes it weave side to side.
            if path is None or since_replan >= 4:
                path = self.planner.plan(cur, goal_world)
                since_replan = 0
            if not path or len(path) < 2:
                if log:
                    print(f"  goto: no path (dist {dist:.2f} m) after {i} actions")
                return {"status": "no_path", "actions": i, "dist": dist}
            since_replan += 1

            wp = next((p for p in path[1:] if math.dist(cur, p) > self.move_step * 0.75),
                      path[-1])
            dx, dz = wp[0] - cur[0], wp[1] - cur[1]
            err = (math.degrees(math.atan2(dx, dz)) - f.pose.yaw_deg + 180.0) % 360.0 - 180.0

            if abs(err) > 12.0:                       # deadband: don't fidget over tiny errors
                self._turn(err)
            else:
                e = self._step("MoveAhead")
                if not e.metadata["lastActionSuccess"]:
                    stuck += 1
                    path = None                       # the map just learned a wall -> replan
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
