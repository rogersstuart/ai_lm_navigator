"""The person in the headset: where they stand in the room, and what they point at."""

import math

import numpy as np

from robot.mujoco_sim import GRID, VISUAL_GROUP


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
               pick=number(raw.get("pick", 0), 1e6), stop=number(raw.get("stop", 0), 1e6), hold=raw.get("hold") is True,
               ipd=number(raw.get("ipd", .064), .09))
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
        aim = raw.get("aim")                          # the right controller: where it is, and which way it points
        if aim is not None:
            if not isinstance(aim, list) or len(aim) != 6:
                raise ValueError("Invalid pointer")
            at, way = np.array([number(v, 100) for v in aim]).reshape(2, 3)
            if abs(np.linalg.norm(way) - 1) > .01:
                raise ValueError("Invalid pointer")
            out["aim"] = (at, way)
    return out


def heading(delta):
    return math.atan2(delta[0], delta[1])


class Observer:
    """World axes are right, forward, up. WebXR uses right, up, back."""

    def __init__(self, robot):
        self.floor = robot._free_cells()
        self.reset = self.world = None                # world: turns directions of their own room into the robot's room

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
        tracked, self.beam = "pose" in command, None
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
            world = self.world = np.array([[c, 0, -s], [-s, 0, -c], [0, 1, 0]])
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
        centre = self.centre = np.array([*self.point, height])
        if "aim" in command:                          # the hand, as far from the eyes as it really is
            at, way = command["aim"]
            self.beam = centre + world @ (at - pos), world @ way
        offsets = (-.5, .5) if tracked else (0,)
        # Overscan lets the headset reproject the previous stereo frame during head turns.
        margin = (command["extent"] - 1) / 2 if tracked else 0
        self.window = (-margin, -margin, 1 + margin, 1 + margin)
        self.eyes = [(centre + right * command["ipd"] * d, forward, up) for d in offsets]


NEAR = math.tan(math.radians(2.5))                    # pointing this close past a small thing still means it


def in_sight(robot, eye, place) -> bool:
    """Nothing in between?"""
    hit, group = np.zeros(1, np.int32), np.array([g == VISUAL_GROUP for g in range(6)], np.uint8)
    far = robot._mj.mj_ray(robot.m, robot.d, np.asarray(eye, float), np.subtract(place, eye), group, 1, -1, hit)
    return far < 0 or far > 0.97


def pointed_at(robot, start, way, things):
    """(object or None, the place hit, how far). `things`: ids of what can be picked up; they are small, so a near miss
    counts, unless something is in front."""
    hit = np.zeros(1, np.int32)
    group = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8)
    far = robot._mj.mj_ray(robot.m, robot.d, start, way, group, 1, robot.m.body("base").id, hit)
    root = robot._geom_root[hit[0]] if far >= 0 else -1
    reach = far if far >= 0 else 6.0
    best = None
    for o in robot.objects:
        if o["id"] not in things:
            continue
        along = float((o["pos"] - start) @ way)
        if o["root"] == root or 0.2 < along < reach + 0.15:
            aside = 0.0 if o["root"] == root else \
                max(0.0, float(np.linalg.norm(o["pos"] - start - along * way)) - o["size"].max() / 2) / along
            if aside < NEAR and (best is None or aside < best[0]):
                best = aside, o
    if best:
        o = best[1]
        return o, o["pos"].copy(), float(max(0.1, (o["pos"] - start) @ way))
    return next((o for o in robot.objects if o["root"] == root), None), start + reach * way, float(reach)
