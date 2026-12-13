"""The vision brain: ONE model looks at the camera frames and decides what the robot does.

Every decision sends GPT the actual camera image(s), a top-down map built from depth, and its own
notes + recent action results. It answers with what it sees (target box, landmarks, mirrors/glass)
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

from robot.perception import _is_reflective, _jpeg_b64, localize_box, surface_mask
from robot.topdown import render_topdown

ACTIONS = ("go_to", "go_to_object", "turn", "forward", "look_around", "explore", "done", "give_up")

SYSTEM_PROMPT = """You are the brain of a wheeled robot in a real home. Your job: FIND the TARGET \
object and stop close to it (within 1.5 m) with it in view. You see through the robot's camera and \
choose its next action; a lower-level navigator drives.

Each turn you get:
- VIEW images: camera pictures taken from where the robot is now (90 degree field of view). Image \
coordinates are normalized [x, y]: x 0=left..1=right, y 0=top..1=bottom.
- A top-down MAP built from the robot's depth sensing. The robot is the red triangle and always \
faces UP. White = open floor, black = obstacle, grey = not seen yet. Blue numbered circles = \
unexplored edges. Dots = remembered objects. Depth is imperfect: when map and camera disagree, \
trust the camera.
- Your NOTES and the results of recent actions.

Actions (set unused fields to null):
- go_to: drive toward something you can see. Give `view` and `point`. Point at open FLOOR you want \
to reach (a doorway, past a counter), or at an object to drive up to it. This is your main action.
- go_to_object: drive back to a remembered object that is not in view. Give `object`.
- turn: rotate in place. Give `degrees`, positive = right, negative = left.
- forward: drive straight without the map, stopping on contact. Give `meters`, negative = back up. \
Use when the map wrongly blocks you or you must back out.
- look_around: sweep the camera left, ahead, right and get all three views.
- explore: drive to a numbered unexplored edge. Give `frontier`.
- done: the target is in view and within about 1.5 m.
- give_up: the target is not reachable anywhere you could still look.

How to search well: use what you SEE and common sense about homes (mugs sit near coffee machines, \
sinks and counters; pillows on beds and sofas). Go where the target is likely, look through \
doorways, and look from a new place rather than repeating yourself. If an action failed, do \
something different. Small objects need a closer look before you rule a surface out.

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
    meters=_nullable(_NUM), object=_nullable(_STR), frontier=_nullable(_INT),
    notes=_STR)


class VisionBrain:
    """Stateless per call apart from NOTES, so cost per decision stays flat over an episode."""

    def __init__(self, model: str | None = None, client=None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=4)
        self.client = client
        self.notes = ""

    def decide(self, target: str, views, topdown, situation: str) -> dict:
        """`views` = [(caption, rgb)]; returns the parsed reply (see SCHEMA)."""
        content = [{"type": "text", "text":
                    f"TARGET: {target}\n{situation}\nNOTES: {self.notes or '(none yet)'}"}]
        for caption, rgb in list(views) + [("MAP (top-down, robot faces up)", topdown)]:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{_jpeg_b64(rgb)}", "detail": "high"}})
        reply = None
        for _ in range(2):                            # one re-ask for an empty/cut-off reply
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": content}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": "robot_decision", "strict": True, "schema": SCHEMA}})
            try:
                reply = json.loads(resp.choices[0].message.content or "")
                break
            except json.JSONDecodeError:
                continue
        if not isinstance(reply, dict):
            raise RuntimeError(f"{self.model} returned no usable decision twice in a row")
        self.notes = str(reply.get("notes") or "")[:2000]
        return reply


    def identify(self, target: str, crop) -> dict:
        """Second look before declaring success: name what is in a zoomed-in crop, THEN judge it.
        Asked without the search context, so the wish to have found it can't colour the answer."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text":
                 "Look at the object in the middle of this zoomed-in photo. First describe its shape "
                 "(opening, handle, neck, proportions) and say what it most likely is. Then decide: "
                 f"is it a {target}? Similar-looking things do not count (a vase, bottle, bowl or "
                 "jar is not a mug). If it is cut off or too unclear to tell, answer false."},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{_jpeg_b64(crop)}", "detail": "high"}}]}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "identify", "strict": True,
                "schema": _obj(shape=_STR, what=_STR, is_target={"type": "boolean"})}})
        return json.loads(resp.choices[0].message.content or "{}")


@dataclass
class View:
    frame: object
    target: object = None                             # Detection of the target in this view
    dets: list = field(default_factory=list)
    surfaces: list = field(default_factory=list)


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
                 log=print) -> None:
        self.c, self.sensor, self.grid, self.follower = c, sensor, grid, follower
        self.memory, self.brain, self.target, self.recorder = memory, brain, target, recorder
        self.dbg = dbg if dbg is not None else {}
        self.log = log
        self.views: list[View] = []
        self.frontiers: list = []                     # [(x, z)], numbered from 1 in the prompt
        self.blocked: list = []                       # explore goals that led nowhere
        self.history: deque = deque(maxlen=8)
        self.trace: list = []
        self._rejected_done = 0
        self._rejected_give_up = False

    # --- looking --------------------------------------------------------------
    def _look(self):
        self.views = [View(self.sensor.read())]

    def _sweep(self):
        """Left, ahead, right -- a natural head-turn. The robot ends up facing right."""
        self.views = []
        for action in ("RotateLeft", "RotateRight", "RotateRight"):
            self.recorder.step(self.c, action, degrees=90)
            self.views.append(View(self.sensor.read()))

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
        lines.append("Recent actions:\n" + ("\n".join(f"- {h}" for h in self.history) or "- none"))
        return "\n".join(lines)

    def _observe_and_decide(self, step, max_steps) -> dict:
        before = self.grid.log.copy(), self.grid.observed.copy()
        for v in self.views:
            self.grid.update(v.frame)
        pose = self.views[-1].frame.pose
        self._refresh_frontiers(pose)
        topdown = render_topdown(
            self.grid, pose, [(e["label"], e["world_xz"]) for e in self.memory.objects],
            [(i + 1, xz) for i, xz in enumerate(self.frontiers)], self.target)
        captions = [f"VIEW {i}: {_side(_wrap(v.frame.pose.yaw_deg - pose.yaw_deg))}"
                    for i, v in enumerate(self.views)]
        reply = self.brain.decide(self.target, list(zip(captions, (v.frame.rgb for v in self.views))),
                                  topdown, self._situation(step, max_steps, pose))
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
            det = localize_box(o.get("box"), o["label"], v.frame)
            if det is not None:
                v.dets.append(det)
        t = reply.get("target")
        v = view_of(t)
        if v is not None:
            v.target = localize_box(t.get("box"), self.target, v.frame)
            if v.target is not None:
                v.dets.append(v.target)
        for s in reply.get("surfaces") or []:
            v = view_of(s)
            if v is not None and _is_reflective(s.get("kind", "")):
                v.surfaces.append(s)
        if any(v.surfaces for v in self.views):       # redo the map without seeing through mirrors
            self.grid.log[:], self.grid.observed[:] = before
            for v in self.views:
                if v.surfaces:
                    v.frame.surface = surface_mask(v.surfaces, v.frame.depth.shape)
                self.grid.update(v.frame)
        for v in self.views:
            self.memory.update(v.dets, step, v.frame.pose)
        last = self.views[-1]
        self.dbg.update(frame=last.frame, dets=last.dets, surfaces=last.surfaces)

    # --- acting ---------------------------------------------------------------
    def _drive(self, goal, arrive_m) -> str:
        """Drive toward a world point for a short stretch, then report back so GPT looks again."""
        self.dbg["goal"] = goal
        start = self.recorder.path_len
        res = self.follower.goto(goal, max_actions=12, log=False, arrive_m=arrive_m)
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
        return f"{what}; moved {moved:.1f} m, {res['dist']:.1f} m from the goal"

    def _act(self, r) -> str:
        """Execute one decision. Returns a plain-language result for the next turn."""
        a = r.get("action")
        if a == "go_to":
            i, pt = r.get("view"), r.get("point")
            if not (isinstance(i, int) and 0 <= i < len(self.views)) or not pt or len(pt) != 2:
                return "invalid: go_to needs a valid view and point [x, y]"
            x, y = pt
            det = localize_box([x - 0.01, y - 0.01, x + 0.01, y + 0.01], "goal", self.views[i].frame)
            if det is None:
                return "invalid: point must be [x, y] in 0..1"
            # Stop short of the target itself: driven right up to, it drops out of the bottom of view.
            t = self.views[i].target
            on_target = t is not None and (t.box[0] - 0.03 <= x <= t.box[2] + 0.03
                                           and t.box[1] - 0.03 <= y <= t.box[3] + 0.03)
            return self._drive(det.world_xz, 1.2 if on_target else 0.35)
        if a == "go_to_object":
            xz = self.memory.find(r["object"]) if r.get("object") else None
            return self._drive(xz, 0.9) if xz else f"invalid: no remembered object {r.get('object')!r}"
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

    def _target_distance(self):
        """Range to the target in the freshest view, or None if it isn't in that view."""
        v = self.views[-1]
        if v.target is None:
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

    def _check_target(self) -> str | None:
        """Zoom in on the claimed target and have it identified. None if it is the target, else
        the reason it was rejected (which is also written into GPT's notes)."""
        v = self.views[-1]
        h, w = v.frame.rgb.shape[:2]
        x0, y0, x1, y1 = v.target.box
        half = max(x1 - x0, y1 - y0, 0.12)           # generous margin: GPT's boxes are approximate
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = v.frame.rgb[int(max(0, cy - half) * h):int(min(1, cy + half) * h),
                           int(max(0, cx - half) * w):int(min(1, cx + half) * w)]
        if crop.size == 0:
            return "its box is outside the image"
        k = max(1, round(512 / max(crop.shape[:2])))
        r = self.brain.identify(self.target, crop.repeat(k, axis=0).repeat(k, axis=1))
        self.log(f"          second look: {r.get('what')} -> {'yes' if r.get('is_target') else 'NO'}")
        if r.get("is_target"):
            return None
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
            args = {k: r[k] for k in ("view", "point", "degrees", "meters", "object", "frontier")
                    if r.get(k) is not None}
            self.dbg["status"] = f"s{step} {a} {args}"
            self.log(f"step {step:2d} | {a} {args} | target {'SEEN' if seen else '-'}"
                     f"{f' ~{dist:.1f} m' if dist is not None else ''} | {r.get('reasoning', '')[:160]}")
            self._film_decision(r)
            end = None
            if a == "done":
                # After two refusals on distance alone, believe GPT: depth can be wrong too.
                if dist is not None and (dist <= self.REACH_M or self._rejected_done >= 2):
                    wrong = self._check_target()
                    if wrong is None:
                        result, end = "accepted", "reached"
                    else:
                        result = f"rejected: {wrong}. Not the target; keep searching elsewhere"
                        self._look()
                else:
                    self._rejected_done += 1
                    result = ("rejected: the target is not in your current forward view; face it"
                              if dist is None else
                              f"rejected: measured about {dist:.1f} m away; get closer")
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
            else:
                result = self._act(r)
                self._look()
            if a != "done":
                self._rejected_done = 0
            self.history.append(f"{a} {json.dumps(args)} -> {result}")
            self.log(f"          -> {result}")
            p = self.views[-1].frame.pose
            self.trace.append({"step": step, "pose": [round(p.x, 2), round(p.z, 2), round(p.yaw_deg)],
                               "target_dist": round(dist, 2) if dist is not None else None,
                               "reply": r, "result": result})
            if end:
                return {"claimed": end == "reached", "steps": step + 1, "reason": end}
        return {"claimed": False, "steps": max_steps, "reason": "timeout"}
