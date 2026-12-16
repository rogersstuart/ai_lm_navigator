"""Free spectator and a simulator-only kitchen inspection route."""

import math
from collections import deque

import numpy as np

from robot.mujoco_sim import CAM_HEIGHT, GRID, _STRUCTURE


def controls(raw):
    """Validate the separate observer channel before accepting any simulation changes."""
    if not isinstance(raw, dict):
        raise ValueError("Invalid observer")

    def number(value, bound):
        if type(value) not in (int, float) or not -bound <= value <= bound:
            raise ValueError("Invalid observer input")
        return value

    out = {key: number(raw.get(key, 0), 1) for key in ("forward", "side", "turn", "tilt")}
    out.update(reset=number(raw.get("reset", 0), 1e6), snap=number(raw.get("snap", 0), 1e6),
               pause=raw.get("pause") is True, ipd=number(raw.get("ipd", .064), .09))
    out["extent"] = number(raw.get("extent", 1.7), 2.5)
    if out["extent"] < 1:
        raise ValueError("Invalid camera extent")
    pose = raw.get("pose")
    if pose is not None:
        if not isinstance(pose, list) or len(pose) != 9:
            raise ValueError("Invalid headset pose")
        position, right, up = np.array([number(v, 100) for v in pose]).reshape(3, 3)
        if (abs(np.linalg.norm(right) - 1) > .001 or abs(np.linalg.norm(up) - 1) > .001
                or abs(right @ up) > .001 or out["ipd"] < .04):
            raise ValueError("Invalid eye geometry")
        out["pose"] = (position, right, up)
    return out


def heading(delta):
    return math.atan2(delta[0], delta[1])


class Observer:
    """World axes are right, forward, up. WebXR uses right, up, back."""

    def __init__(self, robot):
        self.floor = robot._free_cells()
        self.reset = None

    def clear(self, point):
        return (round(point[0] / GRID), round(point[1] / GRID)) in self.floor

    def spawn(self, robot):
        at = np.array([robot.x, robot.z])
        # Prefer a clear sight line and enough distance to see the whole robot.
        def score(cell):
            dx, dz = cell[0] * GRID - at[0], cell[1] * GRID - at[1]
            return abs(math.hypot(dx, dz) - 1.65) + .07 * dz

        candidates = sorted(self.floor, key=score)
        spot = at
        for cell in candidates:
            candidate = np.array(cell, float) * GRID
            if all(self.clear(at + (candidate - at) * t) for t in np.arange(.05, 1, .05)):
                spot = candidate
                break
        self.point, self.yaw = spot, heading(at - spot)
        self.pitch = math.radians(20)
        self.previous = None

    def walk(self, delta):
        # Sweep each axis in small steps. Slide along counters and never jump a wall.
        length = np.linalg.norm(delta)
        if length > .6:  # tracking origin jumped
            return
        count = max(1, math.ceil(length / .035))
        for _ in range(count):
            for axis in range(2):
                step = self.point.copy()
                step[axis] += delta[axis] / count
                if self.clear(step):
                    self.point = step

    def update(self, robot, command, dt):
        tracked = "pose" in command
        key = (command["reset"], tracked)
        if self.reset != key:
            self.spawn(robot)
            self.reset = key
        if tracked:
            pos, right, up = command["pose"]
            back = np.cross(right, up)
            if self.previous is None:
                self.previous = pos
                self.offset = self.yaw - math.atan2(-back[0], back[2])
                self.snap = command["snap"]
            self.offset += math.radians(30) * (command["snap"] - self.snap)
            self.snap = command["snap"]
            s, c = math.sin(self.offset), math.cos(self.offset)
            world = np.array([[c, 0, -s], [-s, 0, -c], [0, 1, 0]])
            self.walk((world @ (pos - self.previous))[:2])
            self.previous = pos
            right, up, forward = world @ right, world @ up, world @ -back
            self.yaw = heading(forward)
            height = np.clip(pos[1], .35, 2.1)
        else:
            self.yaw += command["turn"] * dt * 1.8
            self.pitch = np.clip(self.pitch + command["tilt"] * dt * 1.4, -1.4, 1.4)
            s, c = math.sin(self.yaw), math.cos(self.yaw)
            right = np.array([c, -s, 0.])
            forward = np.array([s * math.cos(self.pitch), c * math.cos(self.pitch), -math.sin(self.pitch)])
            up, height = np.cross(right, forward), 1.62
        s, c = math.sin(self.yaw), math.cos(self.yaw)
        stick = np.array([command["side"], command["forward"]])
        self.walk(np.array([[c, s], [-s, c]]) @ stick * (dt * 1.15 / max(1, np.linalg.norm(stick))))
        centre = np.array([*self.point, height])
        offsets = (-.5, .5) if tracked else (0,)
        # Overscan lets the headset reproject the previous stereo frame during head turns.
        margin = (command["extent"] - 1) / 2 if tracked else 0
        self.window = (-margin, -margin, 1 + margin, 1 + margin)
        self.eyes = [(centre + right * command["ipd"] * d, forward, up) for d in offsets]


class Inspection:
    """Visit distant walkable cells, face visible objects and take an inspection image."""

    def __init__(self, robot):
        self.floor = sorted(robot._free_cells())
        self.route = deque()
        self.index = 0
        self.wait = 0
        self.target = None
        self.label = "Starting inspection"

    def plan(self, robot):
        at = (robot.x, robot.z)
        choices = [p for p in self.floor if math.dist(at, (p[0]*GRID, p[1]*GRID)) > 1.6]
        choices = choices or self.floor
        # Cycle through different sections of the floor instead of bouncing between two corners.
        i = int(((self.index * .618034 + .5) % 1) * len(choices))
        self.index += 1
        path = robot._path_to(np.array(choices[i]) * GRID)
        self.route.extend(path)
        self.label = "On patrol"

    @staticmethod
    def face(robot, point, dt):
        dx, dz = point[0] - robot.x, point[1] - robot.z
        angle = math.degrees(math.atan2(dx, dz))
        diff = (angle - robot.yaw + 180) % 360 - 180
        robot.yaw = (robot.yaw + max(-75 * dt, min(75 * dt, diff))) % 360
        return abs(diff) <= 75 * dt

    def tick(self, robot, dt):
        if self.wait > 0:
            self.wait -= dt
            return False
        if self.target is not None:
            name, point = self.target
            if self.face(robot, point, dt):
                distance = math.dist((robot.x, robot.z), point[:2])
                robot.horizon = min(60., max(-30., math.degrees(math.atan2(CAM_HEIGHT - point[2], distance))))
                robot._show()
                robot.camera.rgb(*robot._axes())
                self.label = "Inspecting " + name
                self.wait, self.target = 2., None
            return True
        robot.horizon = 0.
        if not self.route:
            self.plan(robot)
        while self.route and math.dist((robot.x, robot.z), self.route[0]) < .001:
            self.route.popleft()
        if self.route:
            point = self.route[0]
            if self.face(robot, point, dt):
                at = np.array([robot.x, robot.z])
                step = np.array(point) - at
                step *= min(1., .4 * dt / np.linalg.norm(step))
                try:
                    robot.place(*(at + step), robot.yaw)
                except ValueError:
                    self.route.clear()  # diagonal corner was too tight, choose another route
            return True
        eye = np.array([robot.x, robot.z, CAM_HEIGHT])
        candidates = [o for o in robot.objects if not _STRUCTURE.search(o["type"])
                      and .75 < math.dist(eye[:2], o["pos"][:2]) < 3.]
        offset = self.index % max(1, len(candidates))
        for obj in candidates[offset:] + candidates[:offset]:
            if robot._in_line(obj, eye):
                self.target = obj["type"], obj["pos"]
                break
        self.label = "Looking around"
        return True
