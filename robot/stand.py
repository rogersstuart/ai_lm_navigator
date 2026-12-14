"""Where to stand and how to take hold: every side of the table at once, before moving.

  grasps(thing)       all sensible ways to hold it: from above with the fingers turned any way, from the
                      side from any direction, and slanted in between
  Stance.search(...)  every spot on the floor within reach x every grasp: can the arm get there (exact
                      inverse kinematics), is there room for arm and hand (3D map), can the robot get to
                      that spot (floor map)? What is left are ALL sides it can be picked up from, ranked.

This is the inverse-reachability approach used for mobile manipulators; with this arm's closed-form
kinematics the map need not be precomputed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from robot import arm

APPROACH = 0.09                                       # the hand comes in straight over this distance
TIP = arm.TO_PALM + arm.FINGER - arm.TO_GRIP          # the fingertips are this far beyond the grip centre
MARGIN = 0.005                                        # room to keep to everything (the map is not exact)
BODY = 0.20                                           # the robot's own radius
SPARE = 0.030                                         # how much wider than the thing the hand opens


@dataclass
class Thing:
    """What is known about the target."""
    p: np.ndarray                                     # its middle
    width: float
    height: float
    angle: float | None = None                        # of its longest side (map, ccw from x), if long
    length: float | None = None                       # and how long that is

    @property
    def table(self) -> float:
        return float(self.p[2] - self.height / 2)


@dataclass
class Grasps:
    grip: np.ndarray                                  # (n, 3) where the fingertips' middle goes
    out: np.ndarray                                   # (n, 3) where the hand points
    close: np.ndarray                                 # (n, 3) the direction the fingers close in
    gap: np.ndarray                                   # (n,) how far to open
    cost: np.ndarray                                  # (n,) preference, 0 = best


def grasps(t: Thing) -> Grasps:
    rows = []
    oblong = t.angle is not None and t.length is not None and t.length > 1.35 * t.width
    # Only what does not fit into the hand lengthwise dictates how to turn it. (From above, an upright salt shaker
    # easily looks oblong: part of its side is in view. Taking that at its word left hardly any way to hold it.)
    long = oblong and t.length + 0.015 > arm.OPENING
    top = t.p[2] + t.height / 2

    def add(out, close, z, cost):
        wide = t.width
        if oblong and not long:                       # as wide as it is in the direction the fingers close in
            along = abs(close[0] * math.cos(t.angle) + close[1] * math.sin(t.angle))
            wide = max(t.width, t.length * along)
            cost += 0.3 * along
        rows.append((np.array([t.p[0], t.p[1], z]), out, close, min(arm.OPENING, wide + SPARE), cost))
    if t.width + 0.008 <= arm.OPENING:
        # From above. Hold it as low as the fingers reach, but never touch the table.
        z = max(t.table + TIP + 0.004, min(t.p[2], top - 0.02), top - arm.FINGER + 0.035)
        turns = [t.angle + math.pi / 2] if long else np.arange(0, math.pi, math.pi / 12)
        for a in turns:
            for tilt in (0.0, 0.35, 0.7):             # straight down, or leaning (a leaning fingertip
                if tilt and t.height < 0.03:          # can't pick up something flat)
                    continue
                for lean in ((0.0,) if tilt == 0 else (1.0, -1.0)):
                    close = np.array([math.cos(a), math.sin(a), 0.0])
                    level = np.array([-close[1], close[0], 0.0]) * (lean or 1.0)
                    out = math.sin(tilt) * level - math.cos(tilt) * np.array([0, 0, 1.0])
                    add(out, close, z, 0.5 * tilt)
        # From the side: for things tall enough to stand clear of the table between the fingers.
        if t.height > 0.055 and not long:
            z = float(np.clip(t.p[2], t.table + 0.030, top - 0.012))
            for a in np.arange(0, 2 * math.pi, math.pi / 18):
                for dip in (0.0, 0.3, 0.6):
                    level, close = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
                    add(math.cos(dip) * level - math.sin(dip) * np.array([0, 0, 1.0]), close,
                        z, 0.25 if t.height > 0.10 else 0.45)
    if not rows:
        e = np.zeros((0, 3))
        return Grasps(e, e, e, np.zeros(0), np.zeros(0))
    return Grasps(*(np.array(c) for c in zip(*rows)))


def to_robot(v, at, point=True):
    """Map coordinates (..., 3) -> the frame of a robot standing at (x, y, yaw in degrees, clockwise)."""
    a = math.radians(at[2])
    v = np.asarray(v, float)
    x, y = (v[..., 0] - at[0], v[..., 1] - at[1]) if point else (v[..., 0], v[..., 1])
    return np.stack([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), v[..., 2]], -1)


def to_map(v, at, point=True):
    a = math.radians(at[2])
    x, y = v[..., 0], v[..., 1]
    return np.stack([x * math.cos(a) + y * math.sin(a) + at[0] * point,
                     -x * math.sin(a) + y * math.cos(a) + at[1] * point, v[..., 2]], -1)


def room(space, q, at, gap=arm.OPENING) -> np.ndarray:
    """(...,) how much room the arm has in pose(s) `q` with the robot at `at`: to everything in the map and
    to the robot itself. Negative = collision."""
    c, r = arm.balls(q, gap)
    gaps = space.distance(to_map(c, at)) - r
    inside = np.hypot(c[..., 0], c[..., 1]) + r < BODY            # where the robot itself stands is nothing else
    return np.minimum(np.where(inside, 1.0, gaps).min(-1), arm.self_clearance(q))


@dataclass
class Option:
    """One way to do it: stand here, hold it like this."""
    at: tuple                                         # (x, y, yaw)
    q: np.ndarray                                     # joints when holding it
    q_before: np.ndarray                              # joints APPROACH before that
    grasp: int
    gap: float
    room: float
    cost: float


@dataclass
class Stance:
    """All places to stand, best first, and what was found for every spot looked at (for the screen)."""
    options: list[Option] = field(default_factory=list)
    spots: dict = field(default_factory=dict)         # (x, y) -> "good" | "blocked" | "far"

    def sides(self) -> int:
        """From how many of the 8 compass directions it can be taken."""
        return len({round(math.degrees(math.atan2(*o.side)) / 45) % 8 for o in self.options if hasattr(o, "side")})


def ways(space, thing: Thing, g: Grasps, at, most=24, margin=MARGIN, blind=0.35) -> list[Option]:
    """Every way to take hold of it from one place to stand, best first. `blind`: how much of the arm may be in
    space nobody has looked into."""
    if not len(g.grip):
        return []
    grip, out, close = to_robot(g.grip, at), to_robot(g.out, at, False), to_robot(g.close, at, False)
    q = arm.inverse(grip, out, close)                 # (n, 4, 6)
    before = arm.inverse(grip - APPROACH * out, out, close)
    i, k = np.nonzero(~np.isnan(q[..., 0]) & ~np.isnan(before[..., 0]))
    if not len(i):
        return []
    order = np.argsort(g.cost[i], kind="stable")
    found = []
    for part in np.array_split(order, max(1, len(order) // 64)):
        a, b = i[part], k[part]
        free = np.minimum(_room_each(space, q[a, b], at, g.gap[a]), _room_each(space, before[a, b], at, g.gap[a]))
        good = np.flatnonzero(free > margin)
        if not len(good):
            continue
        # How much of the arm would be in space nobody has looked into? (Behind a plain wall, for example.)
        unseen = space.unseen(to_map(arm.balls(q[a[good], b[good]])[0], at)).mean(-1)
        for n, dark in zip(good, unseen):
            if dark <= blind:
                found.append(Option(tuple(at), q[a[n], b[n]], before[a[n], b[n]], int(a[n]), float(g.gap[a[n]]),
                                    float(free[n]), float(g.cost[a[n]] + 8 * max(0.0, 0.03 - free[n]) + 4 * dark)))
        if len(found) >= most:
            break
    return sorted(found, key=lambda o: o.cost)


def _room_each(space, q, at, gaps):
    out = np.empty(len(q))
    for gap in np.unique(gaps):
        m = gaps == gap
        out[m] = room(space, q[m], at, gap)
    return out


def search(space, thing: Thing, walk, avoid=(), step=0.10, reach=0.95, margin=MARGIN, blind=0.35) -> Stance:
    """Look at every spot of the floor around the target. `walk(x, y)` -> metres to get there (inf =
    impossible). Robot coordinates on the floor are (x, y) of the map, yaw clockwise from +y. `margin`: room
    to insist on; from afar the map is rough, so then even a little too tight may be worth a closer look."""
    g, found = grasps(thing), Stance()
    x0, y0 = thing.p[:2]
    n = int(reach / step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = x0 + i * step, y0 + j * step
            away = math.hypot(x - x0, y - y0)
            if not 0.30 < away < reach:
                continue
            far = walk(x, y)
            if not math.isfinite(far):
                continue
            key = (round(x, 2), round(y, 2))
            if any(math.dist((x, y), a) < 0.18 for a in avoid):
                found.spots[key] = "tried"
                continue
            ahead = math.degrees(math.atan2(x0 - x, y0 - y))
            best = None
            for turn in (0.0, 35.0, -35.0):           # the arm's shoulder is on one side: turning helps
                at = (x, y, (ahead + turn) % 360)
                w = ways(space, thing, g, at, most=6, margin=margin, blind=blind)
                if w:
                    o = w[0]
                    o.cost += far + 0.002 * abs(turn) + (0.15 if len(w) < 3 else 0.0)
                    if best is None or o.cost < best.cost:
                        best = o
                if best is not None and turn == 0.0:
                    break
            found.spots[key] = "good" if best else "blocked"
            if best:
                found.options.append(best)
    found.options.sort(key=lambda o: o.cost)
    return found
