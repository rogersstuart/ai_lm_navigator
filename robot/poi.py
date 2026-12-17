"""Points-of-interest search: GPT looks and judges, geometry navigates.

GPT never drives. It is shown photos and answers with places worth checking -- a point in a picture,
a name, and how likely the target is there. Each point is pinned to the map once (camera ray + depth
from the depth model) and stays pinned. The robot then works through the pins on its own:

    look around -> GPT pins places -> zoom in on the best ones from right here -> walk to the most
    promising (likely AND near) -> look again -> ... -> a zoomed-in second look confirms the target

Already-visited places are closed for good, so nothing is forgotten or checked twice, and GPT is asked
only when there is something new to see. Unexplored map edges are the fallback when no pins are left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot.brain import (_INT, _NUM, _NUMS, _STR, VisionAgent, VisionBrain, View, _nullable, _obj,
                         _side, _wrap)
from robot.perception import localize_box
from robot.targets import describe
from robot.topdown import render_topdown

SURVEY_PROMPT = """You are the eyes and judgement of a home robot that is searching for a TARGET. You \
do not drive: you look at photos and say which places are worth checking. The robot pins them on its \
map, zooms in on them, walks to the best ones and shows you what it finds.

You get photos (some are CLOSE-UPS of part of another photo) and a top-down MAP (robot = red triangle, \
facing up; blue numbers = places already pinned). Image coordinates are [x, y] from 0 to 1: x 0=left, \
y 0=top.

Answer with:
- scene: one sentence on what these photos show and where the target would sensibly be.
- target: only if you can actually SEE the target, its view and a tight box [x0, y0, x1, y1]. Never a \
merely similar object, and never a reflection.
- points: NEW places worth checking, at most 6, best first. `point` must be exactly ON the thing. Good \
points: a surface where the target would be kept or left (the counter by the coffee machine, a sink, \
a table), or a small object that might be the target but is too far away to tell. Use kind "surface" \
for those, and kind "opening" for a doorway or passage (point at its FLOOR) that leads somewhere \
promising you cannot see into. Skip places already pinned and surfaces you can already see are empty.
- pins: for pinned places visible in these photos, an updated chance. 0 = you looked properly and the \
target is not there.
- chance: 0-100, how likely the target is at that spot. Use what you see AND common sense about homes; \
be decisive, spread the numbers out.
- surfaces: every mirror, window or glass panel (depth fails on them)."""

SURVEY_SCHEMA = _obj(
    scene=_STR,
    target=_nullable(_obj(view=_INT, box=_NUMS)),
    points={"type": "array", "items": _obj(what=_STR, kind={"type": "string", "enum":
            ["surface", "opening"]}, view=_INT, point=_NUMS, chance=_NUM)},
    pins={"type": "array", "items": _obj(id=_INT, chance=_NUM)},
    surfaces={"type": "array", "items": _obj(kind=_STR, view=_INT, box=_NUMS)})


class PoiBrain(VisionBrain):
    def survey(self, target: str, views, topdown, situation: str) -> dict:
        return self._ask(SURVEY_PROMPT, f"TARGET: {describe(target)}\n{situation}",
                         list(views) + [("MAP (top-down, robot faces up)", topdown)],
                         "survey", SURVEY_SCHEMA)


@dataclass
class Pin:
    id: int
    what: str
    kind: str                                         # surface | opening | edge
    xz: tuple
    chance: float
    open: bool = True                                 # False once checked or unreachable
    peeked: bool = False                              # already zoomed in on from a distance


class PoiAgent(VisionAgent):
    PEEKS = 3                                         # close-ups per look-around
    MERGE_M = 0.6                                     # nearer than this = the same place

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self.pins: list[Pin] = []
        self.calls = 0
        self.looked_from: list = []                   # where this job took its photos from

    # --- photos -----------------------------------------------------------------
    def _photo(self) -> View:
        """The current view plus a high-resolution photo of it (3 x 3 tiles of the sensor image), so
        any part can be enlarged later without turning back to it."""
        v = View(self.sensor.read())
        self.looked_from.append((v.frame.pose.x, v.frame.pose.z))
        v.photo = None
        if hasattr(self.c, "zoom_image"):
            t = [k / 3 for k in range(4)]
            v.photo = np.vstack([np.hstack([self.c.zoom_image((t[i], t[j], t[i + 1], t[j + 1]))
                                            for i in range(3)]) for j in range(3)])
        return v

    def _sweep_photos(self) -> list[View]:
        out = []
        for action in ("RotateLeft", "RotateRight", "RotateRight"):
            self.recorder.step(self.c, action, degrees=90)
            out.append(self._photo())
        return out

    def _enlarge(self, v: View, x: float, y: float, zoom: float = 3.0) -> View:
        """Close-up cut out of a photo already taken."""
        half = 0.5 / zoom
        cx, cy = (min(max(q, half), 1 - half) for q in (x, y))
        win = (cx - half, cy - half, cx + half, cy + half)
        src = v.photo if v.photo is not None else v.frame.rgb
        h, w = src.shape[:2]
        pic = src[int(win[1] * h):int(win[3] * h), int(win[0] * w):int(win[2] * w)]
        return View(v.frame, window=win, closeup=np.ascontiguousarray(pic))

    def _find_in(self, v: View, pin: Pin):
        """(x, y) of a pin in a view, or None if it is not in the picture."""
        p, intr = v.frame.pose, v.frame.intr
        d, bearing = self._rel(pin.xz, p)
        if abs(bearing) > 43 or d < 0.3:
            return None
        w = v.frame.rgb.shape[1]
        x = (intr.cx + intr.fx * math.tan(math.radians(bearing))) / w
        drop = p.cam_height - (0.0 if pin.kind != "surface" else 0.9)       # counters are ~0.9 m high
        y = 0.5 + drop / (d * math.cos(math.radians(bearing))) / 2
        return x, min(y, 0.95)

    # --- asking GPT ---------------------------------------------------------------
    def _survey(self, views, captions) -> None:
        self.views = views
        before = self.grid.log.copy(), self.grid.observed.copy()
        for v in views:
            if v.closeup is None:
                self._add_to_map(v.frame)
        pose = self.sensor.read().pose
        open_ = [p for p in self.pins if p.open]
        lines = ["Pinned places still to check: " + ("; ".join(
            f"{p.id}: {p.what} ({d:.1f} m, {_side(b)}, chance {p.chance:.0f})"
            for p in open_ for d, b in [self._rel(p.xz, pose)]) or "none")]
        done = [p.what for p in self.pins if not p.open and p.kind != "edge"]
        if done:
            lines.append("Places already checked, target not there: " + "; ".join(done))
        if self.ruled_out:
            lines.append("Objects already checked up close, NOT the target: " +
                         "; ".join(w for w, _ in self.ruled_out))
        topdown = render_topdown(self.grid, pose, frontiers=[(p.id, p.xz) for p in open_])
        r = self.brain.survey(self.target, list(zip(captions, (v.shown for v in views))), topdown,
                              "\n".join(lines))
        self.calls += 1
        # Reuse the shared handling of the target box and mirrors; points double as labelled objects
        # so that they show up in the debug video.
        pts = [q for q in r.get("points") or [] if len(q.get("point") or []) == 2]
        r["objects"] = [{"label": q["what"], "view": q["view"], "box": [
            q["point"][0] - .03, q["point"][1] - .03, q["point"][0] + .03, q["point"][1] + .03]}
            for q in pts]
        self._ingest(r, self.calls, before)
        self.log(f"  GPT {self.calls}: {r.get('scene', '')[:150]}")
        for u in r.get("pins") or []:
            for p in self.pins:
                if p.id == u.get("id") and p.open:
                    p.chance = float(u.get("chance") or 0)
                    if p.chance <= 2:
                        p.open = False
                        self.log(f"      pin {p.id} ruled out: {p.what}")
        for q in pts:
            if 0 <= q["view"] < len(views):
                self._pin(q, views[q["view"]])
        self._film_decision(r)
        self.trace.append({"call": self.calls, "pose": [round(pose.x, 2), round(pose.z, 2),
                           round(pose.yaw_deg)], "reply": {k: v for k, v in r.items() if k != "objects"},
                           "pins": [vars(p).copy() for p in self.pins]})

    def _pin(self, q, v: View) -> None:
        """Image point -> place on the map, once."""
        x, y = v.whole(q["point"])
        det = localize_box([x - .015, y - .015, x + .015, y + .015], q["what"], v.frame)
        if det is None:
            return
        chance = float(q.get("chance") or 0)
        for p in self.pins:
            if p.kind == q["kind"] and math.dist(p.xz, det.world_xz) < self.MERGE_M:
                if p.open:
                    p.chance = max(p.chance, chance)
                return                                # known place (if closed: it stays closed)
        self.pins.append(Pin(len(self.pins) + 1, q["what"][:60], q["kind"], det.world_xz, chance))
        self.log(f"      pin {len(self.pins)}: {q['what'][:60]} ({q['kind']}, {det.distance:.1f} m away, "
                 f"chance {chance:.0f})")

    # --- acting -------------------------------------------------------------------
    def _confirmed(self) -> bool:
        """If GPT marked the target: turn to it, zoom in, and have it identified independently."""
        if self._target_view() is None:
            return False
        self.dbg["status"] = f"taking a closer look: is this the {self.target}?"
        return self._check_target() is None           # (a lookalike is remembered as ruled out)

    def _peek(self) -> bool:
        """Zoom in on the most promising pins that are in the photos just taken. True if asked."""
        shots = []
        for p in sorted((p for p in self.pins if p.open and not p.peeked and p.kind == "surface"),
                        key=lambda p: -p.chance):
            for v in self.views:
                at = self._find_in(v, p) if v.closeup is None else None
                if at and len(shots) < self.PEEKS:
                    p.peeked = True
                    d = math.dist(p.xz, (v.frame.pose.x, v.frame.pose.z))
                    shots.append((self._enlarge(v, *at, zoom=min(4.0, max(2.0, d))),
                                  f"VIEW {len(shots)}: CLOSE-UP of pin {p.id} ({p.what}), {d:.1f} m away"))
                    break
        if not shots:
            return False
        self.dbg["status"] = "zooming in on the best places from here"
        self._survey([s for s, _ in shots], [c for _, c in shots])
        return True

    def _next_pin(self) -> Pin | None:
        """Most promising place for the walk it takes; unexplored edges only when nothing else is left."""
        p = self.sensor.read().pose
        here = (p.x, p.z)
        best = max((q for q in self.pins if q.open), default=None,
                   key=lambda q: (q.chance + 3) / (2.0 + math.dist(q.xz, here)))
        if best is None:
            self._refresh_frontiers(p)
            if self.frontiers:
                # Nearest first, but far enough that the view will actually be a new one.
                far = [f for f in self.frontiers if math.dist(f, here) >= 1.2]
                goal = far[0] if far else self.frontiers[-1]
                best = Pin(len(self.pins) + 1, "unexplored edge of the map", "edge", goal, 5)
                self.pins.append(best)
            elif (goal := self._not_looked_from(here)) is not None:
                # The map may be complete from earlier jobs (robot/keeper.py), but GPT has not seen those parts of the
                # room with THIS target in mind: go and look from there.
                best = Pin(len(self.pins) + 1, "part of the room not looked at in this search", "edge", goal, 5)
                self.pins.append(best)
        return best

    def _not_looked_from(self, here, far=2.0):
        """The nearest open floor more than `far` from everywhere this search has looked from (or None)."""
        g = self.grid
        if g.origin is None:
            return None
        rows, cols = np.nonzero(g.prob() < g.free_thr)
        if not len(rows):
            return None
        x = (cols - g.n / 2 + 0.5) * g.res + g.origin[0]
        z = (rows - g.n / 2 + 0.5) * g.res + g.origin[1]
        tried = self.looked_from + [p.xz for p in self.pins if p.kind == "edge"] + list(self.blocked)
        if tried:
            gap = np.min(np.hypot(x[:, None] - np.array([t[0] for t in tried]), z[:, None] - np.array([t[1] for t in tried])), 1)
            keep = gap > far
            x, z = x[keep], z[keep]
        if not len(x):
            return None
        k = int(np.argmin(np.hypot(x - here[0], z - here[1])))
        return float(x[k]), float(z[k])

    def _visit(self, pin: Pin) -> None:
        """Walk to a pin and photograph it. No GPT involved."""
        self.dbg.update(status=f"walking to pin {pin.id}: {pin.what}", goal=pin.xz)
        start = self.recorder.path_len
        if pin.kind == "surface":                     # stand back a little: things on a counter drop
            res = self.follower.goto(pin.xz, max_actions=45, log=False, arrive_m=0.9,   # out of the
                                     beside=(0.8, 1.4, 1.1))                            # picture up close
        else:
            res = self.follower.goto(pin.xz, max_actions=45, log=False, arrive_m=0.35)
        pin.open = False
        if pin.kind == "edge":
            self.blocked.append(pin.xz)
        self.log(f"  -> pin {pin.id} ({pin.what}): {res['status']}, walked "
                 f"{self.recorder.path_len - start:.1f} m")
        if pin.kind == "surface":
            p = self.sensor.read().pose
            turn = self._rel(pin.xz, p)[1]
            if abs(turn) > 3:
                self.recorder.step(self.c, "RotateRight" if turn > 0 else "RotateLeft", degrees=abs(turn))
            v = self._photo()
            self._survey([v, self._enlarge(v, 0.5, 0.7, 2.0)],
                         [f"VIEW 0: standing at pin {pin.id} ({pin.what})",
                          "VIEW 1: CLOSE-UP of the lower middle of view 0"])
        else:
            self._look_around()

    def find_again(self):
        """Is the target in the picture right now? Its box, or None. (One or two questions to GPT.)"""
        self.claim = None
        self._survey([self._photo()], ["VIEW 0: the same place once more; the target was here a moment ago"])
        return self.claim["box"] if self._confirmed() and self.claim else None

    def _look_around(self) -> None:
        self.dbg["status"] = "looking around"
        views = self._sweep_photos()
        yaw = self.sensor.read().pose.yaw_deg
        self._survey(views, [f"VIEW {i}: {_side(_wrap(v.frame.pose.yaw_deg - yaw))}"
                             for i, v in enumerate(views)])

    def run(self, max_steps: int) -> dict:
        """`max_steps` = the most GPT surveys to spend."""
        self.recorder.capture(self.c)
        self._look_around()
        while True:
            if self._confirmed():
                x, z = self.claim["xz"]
                self.log(f"  FOUND the {self.target} at about ({x:.1f}, {z:.1f})")
                return {"claimed": True, "steps": self.calls, "reason": "identified"}
            if self.calls >= max_steps:
                return {"claimed": False, "steps": self.calls, "reason": "timeout"}
            if self._peek():
                continue
            pin = self._next_pin()
            if pin is None:
                return {"claimed": False, "steps": self.calls, "reason": "searched everywhere"}
            self._visit(pin)
