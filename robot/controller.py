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

    def _step(self, action):
        e = self.recorder.step(self.c, action) if self.recorder else self.c.step(action=action)
        self.grid.update(self.sensor.read())          # map grows as we move
        return e

    def goto(self, goal_world, max_actions: int = 80, log: bool = True) -> dict:
        stuck = 0
        for i in range(max_actions):
            f = self.sensor.read()
            cur = (f.pose.x, f.pose.z)
            dist = math.dist(cur, goal_world)
            if dist <= self.arrive_m:
                if log:
                    print(f"  goto: arrived ({dist:.2f} m) in {i} actions")
                return {"status": "arrived", "actions": i, "dist": dist}

            path = self.planner.plan(cur, goal_world)
            if not path or len(path) < 2:
                if log:
                    print(f"  goto: no path (dist {dist:.2f} m) after {i} actions")
                return {"status": "no_path", "actions": i, "dist": dist}

            # Aim at the first waypoint that is at least half a step away.
            wp = next((p for p in path[1:] if math.dist(cur, p) > self.move_step * 0.5),
                      path[-1])
            dx, dz = wp[0] - cur[0], wp[1] - cur[1]
            target_yaw = math.degrees(math.atan2(dx, dz))    # heading = (sin yaw, cos yaw)
            err = (target_yaw - f.pose.yaw_deg + 180.0) % 360.0 - 180.0

            if abs(err) > self.turn_step / 2.0:
                self._step("RotateRight" if err > 0 else "RotateLeft")
            else:
                e = self._step("MoveAhead")
                if not e.metadata["lastActionSuccess"]:
                    # Hit something the map hadn't marked yet; the update above captured it,
                    # so turn a little and let the replanner route around next iteration.
                    stuck += 1
                    self._step("RotateRight")
                    if stuck >= 6:
                        if log:
                            print(f"  goto: stuck after {i} actions (dist {dist:.2f} m)")
                        return {"status": "stuck", "actions": i, "dist": dist}
                    continue
                stuck = 0
        p = self.sensor.read().pose
        return {"status": "timeout", "actions": max_actions,
                "dist": math.dist((p.x, p.z), goal_world)}
