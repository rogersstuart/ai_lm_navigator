"""The vision brain: ONE model looks at the camera frames and decides what the robot does.

Every decision sends GPT the actual camera image(s), its own notes + recent action results, and in words what the
map knows (unexplored edges, remembered objects). No picture of the map: it did not help (CLAUDE.md, 2026-12-17). It answers with what it sees (target box, landmarks, mirrors/glass)
AND the next action, so seeing and deciding can't disagree. The stack below still does the honest
work: depth places image points in the world, A* plans, the follower drives, the EKF tracks pose.

This replaces the older split, where a detector reduced each frame to labels and a text-only ranker
(which never saw the scene) ordered them. That path is still available as `--brain ranker`.

API failures are RAISED, not swallowed: a robot that silently goes blind looks like bad navigation.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from robot.perception import _is_reflective, _jpeg_b64, localize_box, surface_mask
from robot.targets import describe

ACTIONS = ("go_to", "go_to_object", "turn", "forward", "look_around", "zoom", "explore", "done", "give_up")

SYSTEM_PROMPT = """You are the brain of a wheeled robot in a real home. Your job: FIND the TARGET \
object and stop close to it (within 1.5 m) with it in view. You see through the robot's camera and \
choose its next action; a lower-level navigator drives.

Each turn you get:
- VIEW images: camera pictures taken from where the robot is now (90 degree field of view). Image \
coordinates are normalized [x, y]: x 0=left..1=right, y 0=top..1=bottom.
- In words: the numbered unexplored edges of the robot's own map (distance and direction), remembered \
objects, your NOTES and the results of recent actions. The map comes from depth sensing, which is \
imperfect: when it and the camera disagree, trust the camera.

Actions (set unused fields to null):
- go_to: drive toward something you can see. Give `view` and `point`. Point at open FLOOR you want \
to reach (a doorway, past a counter), or at an object to drive up to it. This is your main action.
- go_to_object: drive back to a remembered object that is not in view. Give `object`.
- turn: rotate in place. Give `degrees`, positive = right, negative = left.
- forward: drive straight without planning, stopping on contact. Give `meters`, negative = back up. \
Use when the robot wrongly thinks the way is blocked, or you must back out.
- look_around: sweep the camera left, ahead, right and get all three views.
- zoom: get a sharp close-up of something in the picture. Give `view`, `point` (right ON the thing, \
not beside it) and `zoom` (2-6). The robot faces it if needed but does not drive. Use it to identify \
small or unclear things before driving to them. Do not zoom on empty surfaces or twice on one thing.
- explore: drive to a numbered unexplored edge. Give `frontier`.
- done: you are sure you see the target, in `target`. The robot double-checks, and drives the last \
stretch by itself if it is still too far.
- give_up: the target is not reachable anywhere you could still look.

How to search well: use what you SEE and common sense about homes (mugs sit near coffee machines, \
sinks and counters; pillows on beds and sofas). Go where the target is likely, look through \
doorways, and look from a new place rather than repeating yourself. If an action failed, do \
something different. Small objects need a closer look before you rule a surface out. The camera looks straight ahead from \
1.6 m up, so things on a counter or in a sink drop out of the picture when you are right next to it: \
look from 1-2.5 m away and zoom.

Perception rules: set `target` only if you genuinely see the TARGET itself, even if its style is \
unusual; never for a different object that merely looks similar. Ignore anything seen in a mirror. \
List every mirror, window and glass panel in `surfaces`, because depth fails on them. List up to 8 \
useful landmarks in `objects`. Boxes are tight [x0, y0, x1, y1] in the coordinates above.

Keep `notes` short and useful: where you have looked, what you ruled out, your plan. They are your \
only long-term memory."""


def _obj(**props):
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


_INT, _NUM, _STR = {"type": "integer"}, {"type": "number"}, {"type": "string"}
_NUMS = {"type": "array", "items": _NUM}
# Field order matters: the model writes what it sees, then its reasoning, then the action.
SCHEMA = _obj(
    target=_nullable(_obj(view=_INT, box=_NUMS)),
    objects={"type": "array", "items": _obj(label=_STR, view=_INT, box=_NUMS)},
    surfaces={"type": "array", "items": _obj(kind=_STR, view=_INT, box=_NUMS)},
    reasoning=_STR,
    action={"type": "string", "enum": list(ACTIONS)},
    view=_nullable(_INT), point=_nullable(_NUMS), degrees=_nullable(_NUM),
    meters=_nullable(_NUM), zoom=_nullable(_NUM), object=_nullable(_STR), frontier=_nullable(_INT),
    notes=_STR)


class VisionBrain:
    """Stateless per call apart from NOTES, so cost per decision stays flat over an episode."""

    def __init__(self, model: str | None = None, client=None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-6-luna")
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=4)
        self.client = client
        self.notes = ""

    used = {"calls": 0, "in": 0, "out": 0}           # all brains together, for eval/metrics.py

    def _create(self, **request):
        resp = self.client.chat.completions.create(**request)
        use = getattr(resp, "usage", None)
        VisionBrain.used["calls"] += 1
        if use is not None:
            VisionBrain.used["in"] += getattr(use, "prompt_tokens", 0) or 0
            VisionBrain.used["out"] += getattr(use, "completion_tokens", 0) or 0
        return resp

    def _ask(self, system: str, text: str, pictures, name: str, schema: dict) -> dict:
        """One question with pictures [(caption, rgb)]; returns the reply parsed against `schema`."""
        content = [{"type": "text", "text": text}]
        for caption, rgb in pictures:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{_jpeg_b64(rgb)}", "detail": "high"}})
        for _ in range(2):                            # one re-ask for an empty/cut-off reply
            resp = self._create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": name, "strict": True, "schema": schema}})
            try:
                reply = json.loads(resp.choices[0].message.content or "")
                if isinstance(reply, dict):
                    return reply
            except json.JSONDecodeError:
                continue
        raise RuntimeError(f"{self.model} returned no usable answer twice in a row")

    def decide(self, target: str, views, situation: str) -> dict:
        """`views` = [(caption, rgb)]; returns the parsed reply (see SCHEMA)."""
        reply = self._ask(SYSTEM_PROMPT, f"TARGET: {describe(target)}\n{situation}\n"
                          f"NOTES: {self.notes or '(none yet)'}", list(views), "robot_decision", SCHEMA)
        self.notes = str(reply.get("notes") or "")[:2000]
        return reply

    def identify(self, target: str, crop) -> dict:
        """Second look before declaring success: name what is in a zoomed-in crop, THEN judge it.
        Asked without the search context, so the wish to have found it can't colour the answer."""
        resp = self._create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text":
                 "Look at the object near the middle of this zoomed-in photo. First describe its shape "
                 "(opening, handle, neck, proportions) and say what it most likely is. Then decide: "
                 f"is it a {describe(target)}? Judge by what people would call it in everyday use. "
                 "Something of a different kind that merely looks similar does not count. If it is "
                 "cut off or too unclear to tell, answer false. If it is, give its tight `box` "
                 "[x0, y0, x1, y1] in this photo (0..1, x from the left, y from the top)."},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{_jpeg_b64(crop)}", "detail": "high"}}]}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "identify", "strict": True,
                "schema": _obj(shape=_STR, what=_STR, is_target={"type": "boolean"},
                               box=_nullable(_NUMS))}})
        return json.loads(resp.choices[0].message.content or "{}")

    def find_close(self, target: str, crop, chosen, knocked: bool = False) -> dict:
        """Just before the hand closes in: where in this close-up from the hand camera is the thing GPT chose? Its box
        lets the robot check that it is aiming at the right thing, and at the right spot of it. `chosen`: the picture
        it was chosen in, with its box drawn (grasp.chosen_picture). Asked for the SAME thing and not for its name:
        from this close a ladle is a stick and a cup seen from above is anything. `knocked`: the hand has just
        knocked against it, and this is the picture to find it in again."""
        near = ("The hand has just knocked against it: it may have fallen over, turned or rolled away, so it may lie "
                "on its side, anywhere in the picture. If several things fit, take the one that is not standing where "
                "it stood in PHOTO 1.") if knocked else (
                "If several things fit (twins like salt and pepper, two potatoes), take the one nearest the middle, "
                "where the hand is aiming, unless its neighbours clearly show that it is the other one; left and "
                "right may be swapped from where the hand looks.")
        photo = lambda p: {"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{_jpeg_b64(p)}", "detail": "high"}}
        resp = self._create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text":
                 f"A robot wants to pick up the {describe(target)} marked with the magenta box in PHOTO 1, taken by "
                 "the camera on its head. PHOTO 2 is a close-up from the camera on its hand, which should now be near "
                 "that object, usually above it. But the robot may have gone to the wrong thing: you are the check. "
                 "Is the very same object in PHOTO 2, and where? Compare colour, material and shape, part by part. "
                 "A different angle, only a part in view or glass being see-through explains a different outline; "
                 "nothing explains a different colour or material. Whether the marked object deserves its name is "
                 f"settled; only compare what you see. {near} "
                 "The robot's dark fingers may show at the lower corners."},
                {"type": "text", "text": "PHOTO 1:"}, photo(chosen),
                {"type": "text", "text": "PHOTO 2:"}, photo(crop),
                {"type": "text", "text":
                 "First `marked`: the marked object's colour, material, shape and parts, and its neighbours in PHOTO 1. "
                 "Then `seen`: the same for the things in PHOTO 2, without assuming that one of them is the marked "
                 "object. Then `same`: which of them fits, and what speaks for and against it. Then its tight `box` "
                 "[x0, y0, x1, y1] in PHOTO 2 (0..1, x from the left, y from the top), around all of it that is in "
                 "view, or null if none of them can be the marked object."}]}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "find_close", "strict": True,
                "schema": _obj(marked=_STR, seen=_STR, same=_STR, box=_nullable(_NUMS))}})
        r = json.loads(resp.choices[0].message.content or "{}")
        if len(r.get("box") or []) != 4:
            r["box"] = None
        return r

    def in_hand(self, target: str, pictures) -> dict:
        """After a grab: is what the robot's hand holds really the target? (Nearby things of another kind get
        picked up now and then; nothing on the robot but GPT can tell a mug from a cup.) `pictures`: from the
        camera on the hand, and maybe a close-up from the head."""
        views = ["PHOTO 1: from a small camera on the hand itself, just behind the two fingers, looking along them "
                 "at what they hold (very close)."]
        if len(pictures) > 1:
            views.append("PHOTO 2: the hand seen from the robot's head; the arm may hide part of it.")
        resp = self._create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text":
                 "A robot hand with two fingers has just lifted something off a surface. " + " ".join(views) +
                 " First describe what the fingers hold (shape, opening, handle, neck, proportions) and say what "
                 f"it most likely is. Then decide: is it a {describe(target)}? Judge by what people would call it "
                 "in everyday use. The fingers are known to hold something, but it may be cut off or hidden in "
                 "the photos, and other things may be in view behind it: judge only what is between the fingers. "
                 "Answer false only if you can clearly see that it is something else. If it is hidden or too "
                 "unclear to tell, answer true."},
                *({"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{_jpeg_b64(p)}", "detail": "high"}} for p in pictures)]}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "in_hand", "strict": True,
                "schema": _obj(shape=_STR, what=_STR, is_target={"type": "boolean"})}})
        return json.loads(resp.choices[0].message.content or "{}")


@dataclass
class View:
    frame: object
    target: object = None                             # Detection of the target in this view
    dets: list = field(default_factory=list)
    surfaces: list = field(default_factory=list)
    window: tuple = (0.0, 0.0, 1.0, 1.0)              # the part of `frame` this view shows
    closeup: object = None                            # its sharp picture, if it is a close-up
    mapped: bool = True                               # False: kept out of the map (taken with the head tilted down)

    @property
    def shown(self):
        return self.frame.rgb if self.closeup is None else self.closeup

    def whole(self, coords):
        """[x, y, ...] in the shown picture -> the same spots in the whole `frame`."""
        x0, y0, x1, y1 = self.window
        try:
            return [(y0 + (y1 - y0) * float(c)) if k % 2 else (x0 + (x1 - x0) * float(c))
                    for k, c in enumerate(coords)]
        except (TypeError, ValueError):
            return coords


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _side(deg: float) -> str:
    if abs(deg) < 10:
        return "straight ahead"
    if abs(deg) > 170:
        return "directly behind you"
    return f"{abs(deg):.0f} deg to your {'right' if deg > 0 else 'left'}"


class VisionAgent:
    """Closed loop: look -> GPT decides -> robot acts -> look again."""

    REACH_M = 1.5

    def __init__(self, c, sensor, grid, follower, memory, brain, target, recorder, dbg=None,
                 log=print, identify_only: bool = True) -> None:
        self.c, self.sensor, self.grid, self.follower = c, sensor, grid, follower
        self.memory, self.brain, self.target, self.recorder = memory, brain, target, recorder
        self.dbg = dbg if dbg is not None else {}
        self.log = log
        self.views: list[View] = []
        self.frontiers: list = []                     # [(x, z)], numbered from 1 in the prompt
        self.blocked: list = []                       # explore goals that led nowhere
        self.history: deque = deque(maxlen=8)
        self.trace: list = []
        self.identify_only = identify_only            # finished once it is sure, without walking up
        self.claim = None
        self.proof = None                             # last close-up shown for identification
        self._rejected_done = 0
        self._rejected_give_up = False
        self.ruled_out: list = []                     # [(what it was, (x, z))] -- never forgotten

    def _add_to_map(self, frame) -> None:
        """A picture taken on purpose, standing still, counts double: one frame alone is not enough
        for the map to call anything open floor, so after a look-around it was still empty."""
        self.grid.update(frame)
        self.grid.update(frame)

    # --- looking --------------------------------------------------------------
    def _look(self):
        self.views = [View(self.sensor.read())]

    def _sweep(self):
        """Left, ahead, right -- a natural head-turn. The robot ends up facing right."""
        self.views = []
        for action in ("RotateLeft", "RotateRight", "RotateRight"):
            self.recorder.step(self.c, action, degrees=90)
            self.views.append(View(self.sensor.read()))

    def _face(self, v, x: float) -> None:
        """Turn the body so that column `x` (0..1) of view `v` is straight ahead."""
        f = v.frame
        ray = math.degrees(math.atan2(x * f.rgb.shape[1] - f.intr.cx, f.intr.fx))
        turn = _wrap(f.pose.yaw_deg + ray - self.sensor.read().pose.yaw_deg)
        if abs(turn) > 1:
            self.recorder.step(self.c, "RotateRight" if turn > 0 else "RotateLeft", degrees=abs(turn))

    def _closeup(self, x: float, y: float, zoom: float) -> View:
        """Sharp close-up around (x, y) of the current picture."""
        half = 0.5 / max(1.5, min(6.0, zoom))
        cx, cy = (min(max(v, half), 1 - half) for v in (x, y))       # keep the window inside
        win = (cx - half, cy - half, cx + half, cy + half)
        f = self.sensor.read()
        if hasattr(self.c, "zoom_image"):
            pic = self.c.zoom_image(win)
        else:                                         # no high-resolution camera: enlarge the crop
            h, w = f.rgb.shape[:2]
            pic = f.rgb[int(win[1] * h):int(win[3] * h), int(win[0] * w):int(win[2] * w)]
            k = max(1, round(512 / max(pic.shape[:2])))
            pic = pic.repeat(k, axis=0).repeat(k, axis=1)
        return View(f, window=win, closeup=np.asarray(pic))

    def _zoom(self, r) -> str:
        i, pt = r.get("view"), r.get("point")
        if not (isinstance(i, int) and 0 <= i < len(self.views)) or not pt or len(pt) != 2:
            return "invalid: zoom needs a valid view and point [x, y]"
        v = self.views[i]
        x, y = v.whole(pt)
        if abs(_wrap(v.frame.pose.yaw_deg - self.sensor.read().pose.yaw_deg)) > 1:
            self._face(v, x)                          # an earlier picture of a sweep: turn to it
            x = 0.5
        self._look()
        self.views.append(self._closeup(x, y, float(r.get("zoom") or 3)))
        return "close-up taken (last view)"

    def _refresh_frontiers(self, pose):
        near = []
        for xz, _ in self.grid.frontier_clusters(min_size=10):
            if any(math.dist(xz, b) < 0.7 for b in self.blocked):
                continue
            near.append((math.dist(xz, (pose.x, pose.z)), xz))
        self.frontiers = [xz for d, xz in sorted(near) if d > 0.6][:8]

    def _rel(self, xz, pose):
        dx, dz = xz[0] - pose.x, xz[1] - pose.z
        return math.hypot(dx, dz), _wrap(math.degrees(math.atan2(dx, dz)) - pose.yaw_deg)

    def _situation(self, step, max_steps, pose) -> str:
        lines = [f"Decision {step + 1} of at most {max_steps}."]
        fr = [f"{i + 1}: {d:.1f} m, {_side(b)}" for i, (d, b) in
              enumerate(self._rel(xz, pose) for xz in self.frontiers)]
        lines.append("Unexplored edges: " + ("; ".join(fr) or "none left on the map"))
        # Distances are recomputed from the CURRENT pose (the tracker's own are from when seen).
        objs = sorted((self._rel(e["world_xz"], pose) + (e["label"],) for e in self.memory.objects),
                      key=lambda r: r[0])[:15]
        lines.append("Remembered objects (rough): " +
                     ("; ".join(f"{n} {d:.1f} m, {_side(b)}" for d, b, n in objs) or "none"))
        if self.ruled_out:
            lines.append("Already checked up close and NOT the target (do not go back to them): " +
                         "; ".join(f"{what} at {d:.1f} m, {_side(b)}" for what, (d, b) in
                                   ((w, self._rel(xz, pose)) for w, xz in self.ruled_out)))
        lines.append("Recent actions:\n" + ("\n".join(f"- {h}" for h in self.history) or "- none"))
        return "\n".join(lines)

    def _observe_and_decide(self, step, max_steps) -> dict:
        before = self.grid.log.copy(), self.grid.observed.copy()
        for v in self.views:
            if v.closeup is None:                     # a close-up is the same frame again
                self._add_to_map(v.frame)
        pose = self.views[-1].frame.pose
        self._refresh_frontiers(pose)
        captions = [f"VIEW {i}: {_side(_wrap(v.frame.pose.yaw_deg - pose.yaw_deg))}"
                    if v.closeup is None else f"VIEW {i}: CLOSE-UP of part of view {i - 1}"
                    for i, v in enumerate(self.views)]
        reply = self.brain.decide(self.target, list(zip(captions, (v.shown for v in self.views))),
                                  self._situation(step, max_steps, pose))
        self._ingest(reply, step, before)
        return reply

    def _ingest(self, reply, step, before):
        """Turn what GPT saw into located detections, object memory and walled-off mirrors."""
        def view_of(item):
            i = item.get("view") if isinstance(item, dict) else None
            return self.views[i] if isinstance(i, int) and 0 <= i < len(self.views) else None

        for o in reply.get("objects") or []:
            v = view_of(o)
            if v is None or o.get("label", "").lower() == self.target.lower():
                continue                              # the target only counts via `target`
            det = localize_box(v.whole(o.get("box")), o["label"], v.frame)
            if det is not None:
                v.dets.append(det)
        t = reply.get("target")
        v = view_of(t)
        if v is not None:
            v.target = localize_box(v.whole(t.get("box")), self.target, v.frame)
            if v.target is not None:
                v.dets.append(v.target)
        for s in reply.get("surfaces") or []:
            v = view_of(s)
            if v is not None and _is_reflective(s.get("kind", "")):
                v.surfaces.append({**s, "box": v.whole(s.get("box"))})
        if any(v.surfaces for v in self.views):       # redo the map without seeing through mirrors
            self.grid.log[:], self.grid.observed[:] = before
            for v in self.views:
                if v.surfaces:
                    v.frame.surface = surface_mask(v.surfaces, v.frame.depth.shape)
                if v.closeup is None and v.mapped:
                    self._add_to_map(v.frame)
        for v in self.views:
            self.memory.update(v.dets, step, v.frame.pose)
        last = self.views[-1]
        self.dbg.update(frame=last.frame, dets=last.dets, surfaces=last.surfaces)

    # --- acting ---------------------------------------------------------------
    def _drive(self, goal, arrive_m, thing: bool = False) -> str:
        """Drive toward a world point for a short stretch, then report back so GPT looks again.
        For a `thing` (as opposed to a spot on the floor), drive to open floor beside it."""
        self.dbg["goal"] = goal
        start = self.recorder.path_len
        res = self.follower.goto(goal, max_actions=12, log=False, arrive_m=arrive_m, beside=thing)
        self.dbg["nav"] = res["status"]
        moved = self.recorder.path_len - start
        p = self.sensor.read().pose
        dist, bearing = self._rel(goal, p)
        if res["status"] != "stuck" and dist > 0.4 and abs(bearing) > 10:
            self.recorder.step(self.c, "RotateRight" if bearing > 0 else "RotateLeft",
                               degrees=abs(bearing))  # end up LOOKING at where we are headed
        what = {"arrived": "arrived", "timeout": "still on the way",
                "no_path": "that is as close as the map allows",
                "stuck": "kept bumping into something"}[res["status"]]
        return f"{what}; moved {moved:.1f} m, {dist:.1f} m from the goal"

    def _act(self, r) -> str:
        """Execute one decision. Returns a plain-language result for the next turn."""
        a = r.get("action")
        if a == "go_to":
            i, pt = r.get("view"), r.get("point")
            if not (isinstance(i, int) and 0 <= i < len(self.views)) or not pt or len(pt) != 2:
                return "invalid: go_to needs a valid view and point [x, y]"
            x, y = self.views[i].whole(pt)
            det = localize_box([x - 0.01, y - 0.01, x + 0.01, y + 0.01], "goal", self.views[i].frame)
            if det is None:
                return "invalid: point must be [x, y] in 0..1"
            # Stop short of the target itself: driven right up to, it drops out of the bottom of view.
            t = self.views[i].target
            on_target = t is not None and (t.box[0] - 0.03 <= x <= t.box[2] + 0.03
                                           and t.box[1] - 0.03 <= y <= t.box[3] + 0.03)
            if on_target:                             # one glance may measure a chair in FRONT of the
                # target; the position triangulated from several views doesn't, so prefer it
                return self._drive(self.memory.trusted_position(self.target) or det.world_xz, 1.1,
                                   thing=True)
            return self._drive(det.world_xz, 0.35)
        if a == "go_to_object":
            xz = self.memory.find(r["object"]) if r.get("object") else None
            return self._drive(xz, 0.9, thing=True) if xz else f"invalid: no remembered object {r.get('object')!r}"
        if a == "explore":
            n = r.get("frontier")
            if not (isinstance(n, int) and 1 <= n <= len(self.frontiers)):
                return "invalid: no such unexplored edge"
            xz = self.frontiers[n - 1]
            out = self._drive(xz, 0.35)
            if self.dbg.get("nav") in ("no_path", "stuck"):
                self.blocked.append(xz)               # don't offer an unreachable edge again
            return out
        if a == "turn":
            deg = max(-180.0, min(180.0, float(r.get("degrees") or 0)))
            if abs(deg) < 1:
                return "invalid: turn needs degrees"
            self.recorder.step(self.c, "RotateRight" if deg > 0 else "RotateLeft", degrees=abs(deg))
            return "turned"
        if a == "forward":
            m = max(-1.0, min(1.5, float(r.get("meters") or 0)))
            if abs(m) < 0.05:
                return "invalid: forward needs meters"
            start, n = self.recorder.path_len, max(1, round(abs(m) / 0.25))
            for _ in range(n):
                e = self.recorder.step(self.c, "MoveAhead" if m > 0 else "MoveBack",
                                       moveMagnitude=abs(m) / n)
                f = self.sensor.read()
                self.grid.update(f)
                if not e.metadata["lastActionSuccess"]:
                    if m > 0:
                        self.grid.mark_bump(f.pose)
                    return f"bumped into something after {self.recorder.path_len - start:.1f} m"
            return f"moved {self.recorder.path_len - start:.1f} m"
        return "invalid: unknown action"

    def _target_view(self):
        return next((v for v in self.views if v.target is not None), None)

    def _target_distance(self):
        """Range to the target if it is in one of the current views, else None."""
        v = self._target_view()
        if v is None:
            return None
        xz = self.memory.trusted_position(self.target) or v.target.world_xz
        return math.dist(xz, (v.frame.pose.x, v.frame.pose.z))

    def _film_decision(self, r) -> None:
        """Debug video: hold on the picture GPT decided from, with the boxes it drew."""
        if self.recorder.debug_compose is None:
            return
        i = r.get("view")
        seen = [k for k, v in enumerate(self.views) if v.target is not None]
        v = self.views[seen[0] if seen else i if isinstance(i, int) and 0 <= i < len(self.views) else -1]
        self.dbg.update(frame=v.frame, dets=v.dets, surfaces=v.surfaces)
        self.recorder.frames.extend([self.recorder.debug_compose(v.frame.rgb)] * 4)

    def _close_in(self) -> str:
        """The target is confirmed but out of reach: walk ONE leg toward it, then look again. Its
        distance from a single glance can be well off, so it must be re-measured on the way."""
        goal = self.memory.trusted_position(self.target) or self._target_view().target.world_xz
        return self._drive(goal, 0.8, thing=True)

    def _check_target(self) -> str | None:
        """Zoom in on the claimed target and have it identified. None if it is the target, else
        the reason it was rejected (which is also written into GPT's notes)."""
        v = self._target_view()
        x0, y0, x1, y1 = v.target.box
        self._face(v, (x0 + x1) / 2)                  # also leaves the target dead ahead
        close = self._closeup(0.5, (y0 + y1) / 2, 0.4 / max(x1 - x0, y1 - y0, 0.07))
        self.proof = close.closeup
        r = self.brain.identify(self.target, close.closeup)
        self.log(f"          second look: {r.get('what')} -> {'yes' if r.get('is_target') else 'NO'}")
        if r.get("is_target"):
            # Its place in the close-up is far more exact than the first box (a few pixels, then).
            box = close.whole(r.get("box")) if len(r.get("box") or []) == 4 else \
                [0.49, (y0 + y1) / 2 - .01, 0.51, (y0 + y1) / 2 + .01]
            det = localize_box(box, self.target, close.frame)
            self.claim = {"box": list(box), "point": ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                          "xz": self.memory.trusted_position(self.target) or det.world_xz}
            return None
        self.ruled_out.append((str(r.get("what"))[:80].rstrip("."), v.target.world_xz))
        self.memory.forget(self.target)
        v.target = None
        self.brain.notes += f" CORRECTION: the thing I took for the {self.target} is {r.get('what')}."
        return f"a zoomed-in look says it is: {r.get('what')}"

    def run(self, max_steps: int) -> dict:
        self.dbg["status"] = "looking around"
        self.recorder.capture(self.c)
        self._sweep()
        for step in range(max_steps):
            r = self._observe_and_decide(step, max_steps)
            a, dist = r.get("action"), self._target_distance()
            seen = any(v.target is not None for v in self.views)
            args = {k: r[k] for k in ("view", "point", "degrees", "meters", "zoom", "object", "frontier")
                    if r.get(k) is not None}
            self.dbg["status"] = f"s{step} {a} {args}"
            self.log(f"step {step:2d} | {a} {args} | target {'SEEN' if seen else '-'}"
                     f"{f' ~{dist:.1f} m' if dist is not None else ''} | {r.get('reasoning', '')[:160]}")
            self._film_decision(r)
            end = None
            if a == "done":
                if dist is None:
                    result = "rejected: you did not mark the target in any current view"
                    self._look()
                else:
                    # One glance can measure something in front of a half-hidden target, so "close
                    # enough" needs a position confirmed from several views, or a second claim made
                    # after moving in.
                    sure = self._rejected_done > 0 or self.memory.trusted_position(self.target)
                    wrong = self._check_target()      # right thing? then: close enough?
                    if wrong is not None:
                        result = f"rejected: {wrong}. Not the target; keep searching elsewhere"
                    elif self.identify_only:
                        result, end = "accepted: identified", "identified"
                    elif (sure and dist <= self.REACH_M) \
                            or (self._rejected_done >= 2 and dist <= self.REACH_M + 0.1):
                        result, end = "accepted", "reached"       # (3rd time: allow for depth error)
                    else:
                        self._rejected_done += 1
                        result = (f"it IS the target, but about {dist:.1f} m away. Closing in: "
                                  f"{self._close_in()}. Say done again if you still see it")
                    if not end:
                        self._look()
            elif a == "give_up":
                if self.frontiers and not self._rejected_give_up:
                    self._rejected_give_up = True
                    result = "rejected once: unexplored edges remain; give up again if you are sure"
                    self._look()
                else:
                    result, end = "accepted", "gave_up"
            elif a == "look_around":
                self._sweep()
                result = "swept left, ahead, right"
            elif a == "zoom":
                result = self._zoom(r)
            else:
                result = self._act(r)
                self._look()
            self.history.append(f"{a} {json.dumps(args)} -> {result}")
            self.log(f"          -> {result}")
            p = self.views[-1].frame.pose
            self.trace.append({"step": step, "pose": [round(p.x, 2), round(p.z, 2), round(p.yaw_deg)],
                               "target_dist": round(dist, 2) if dist is not None else None,
                               "reply": r, "result": result})
            if end:
                return {"claimed": end in ("reached", "identified"), "steps": step + 1, "reason": end}
        return {"claimed": False, "steps": max_steps, "reason": "timeout"}
