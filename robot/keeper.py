"""The robot's floor map, kept from the moment it is switched on in a room for as long as it stays there: its memory.

Every job starts from it and adds to it (agent.build_robot, drills.grab take `grid`), so the robot no longer looks around
first where it already knows its way (robot/drills.py: _knows_around), and the X-ray keeps growing. Between jobs it
still takes a picture whenever it has been moved or turned (somebody steered it), its head tilted, or the room was
rearranged, as a real robot's mapping runs all the time. Positions are the room's: in the app the robot knows where it
is exactly (no drift), so the map stays right when somebody places it elsewhere.
"""

from __future__ import annotations

import math


class MapKeeper:
    MOVED, TURNED = 0.2, 15.0                         # m, degrees: a new picture after this much ...
    STILL = 0.4                                       # s ... once it has stood still this long (a picture holds the robot
    FAR, ROUND = 1.0, 45.0                            # 35-165 ms: not while somebody drives it), or moved this much anyway

    def __init__(self, c) -> None:
        from robot.mapping import OccupancyGrid
        from robot.runner import make_depth_source
        from robot.sensors import ThorSensorSource
        self.c, self.grid = c, OccupancyGrid()
        self.sensor = ThorSensorSource(c, depth_source=make_depth_source("neural", "ground"))
        self.seen = None                              # where from (x, z, yaw, tilt, room changes) the last picture was
        self.on_picture = None                        # fn(frame, grid): somebody wants to see it too (the X-ray)
        self.pictures = 0
        self._moving = (None, 0.0)                    # where it was when last asked, and since when it has been there

    def _here(self):
        c = self.c
        return c.x, c.z, c.yaw, c.horizon, getattr(c, "changes", 0)

    def due(self, now=None) -> bool:
        """Has it moved, turned, tilted its head, or has the room changed, since its last picture, and is it standing
        still now (or has it gone far)? `now`: time.monotonic(), as often as one likes."""
        import time
        now = time.monotonic() if now is None else now
        here = self._here()
        if here != self._moving[0]:
            self._moving = here, now
        if self.seen is None:
            return True
        (x, z, yaw, tilt, changes), (x2, z2, yaw2, tilt2, changes2) = self.seen, here
        gone, turned = math.dist((x, z), (x2, z2)), abs((yaw2 - yaw + 180) % 360 - 180)
        if gone > self.FAR or turned > self.ROUND:
            return True
        changed = gone > self.MOVED or turned > self.TURNED or tilt != tilt2 or changes != changes2
        return changed and now - self._moving[1] >= self.STILL

    def noted(self) -> None:
        """A job has just mapped from where it is now."""
        self.seen = self._here()

    def picture(self):
        """A fresh picture from where it is now, and from where (whoever calls this holds the robot; it is quick)."""
        e = self.c.step("Pass")
        ranges = getattr(self.c, "floor_ranges", None)
        e.low = ranges() if ranges is not None else None            # (the low sensors, at the same moment)
        return e, self._here()

    def depth_of(self, event):
        """Its depth and pose (the slow part: the depth model; nobody needs to hold the robot for it)."""
        return self.sensor.read(event)

    def add(self, frame, here) -> None:
        """Into the map (whoever calls this holds the robot, so that no job is changing the map meanwhile)."""
        self.grid.last_pose = frame.pose
        self.grid.update(frame)
        self.pictures += 1
        self.seen = here
        if self.on_picture is not None:
            self.on_picture(frame, self.grid)

    def look(self) -> None:
        """All three at once (whoever calls this holds the robot)."""
        event, here = self.picture()
        self.add(self.depth_of(event), here)
