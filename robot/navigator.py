"""Nav2-style NavigateToPose: drive to a goal pose via the global planner + pure-pursuit
controller, with escalating RECOVERY behaviors on failure.

This mirrors ROS 2 Nav2's behavior-tree navigation (ComputePathToPose -> FollowPath, with a
recovery subtree) so the object-goal layer above it is portable: in sim this drives the AI2-THOR
agent; on the Pi the same goal poses drive real Nav2. Motion is always PLAN-TO-A-GOAL, never a
reactive image servo -- which is what removes the wandering / wrong-object behaviour.

Recovery ladder (Nav2): the controller (`Follower.goto`) already replans every few steps (the
"clear costmap + replan" effect). On a hard failure (no_path / stuck) the Navigator escalates:
back up -> spin to re-observe and free the local map -> retry; abort after a few attempts.
"""

from __future__ import annotations


class Navigator:
    def __init__(self, follower, grid, recorder, sensor) -> None:
        self.follower = follower
        self.grid = grid
        self.recorder = recorder
        self.sensor = sensor
        self.c = follower.c

    def _recover(self, level: int) -> None:
        self.recorder.step(self.c, "MoveBack", moveMagnitude=0.25)     # 1) back up
        self.grid.update(self.sensor.read())
        if level >= 2:                                                 # 2) spin to re-observe
            for _ in range(6):
                self.recorder.step(self.c, "RotateRight", degrees=30)
                self.grid.update(self.sensor.read())

    def navigate_to_pose(self, goal, max_actions: int = 60, retries: int = 2, log: bool = False):
        """Drive to `goal` (world x,z). Returns the Follower result dict; status 'arrived' on
        success, else 'no_path'/'stuck'/'timeout' after the recovery ladder is exhausted."""
        res = self.follower.goto(goal, max_actions=max_actions, log=log)
        tries = 0
        while res["status"] in ("no_path", "stuck") and tries < retries:
            tries += 1
            self._recover(tries)
            res = self.follower.goto(goal, max_actions=max_actions, log=log)
        return res
