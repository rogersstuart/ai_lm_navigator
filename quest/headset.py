"""The headset joins the app's own robot (gui/session.py): there is one robot and one room, on the screen and in VR.

  look      walk around in the room, or look through the robot's cameras
  point     the trigger says WHICH thing; how to get there and pick it up is the robot's business (robot/drills.py:
            grab). What GPT does with a box, the person does here by pointing.
  steer     take over at any time: drive and move the arm together (robot/manual.py), then hand back

The headset asks for each picture (`frame`, one JSON in, one packet of JPEGs out) and says in the same breath what its
controllers do. A movement counts only with the ticket of the picture before it: what can no longer be seen can't be
steered. quest/lan.py brings it over from Wi-Fi.
"""

from __future__ import annotations

import json
import math
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from gui.live import SIZE
from quest.observer import Observer, controls, in_sight, pointed_at
from quest.render import PROFILES, Mirror
from robot import arm, stereo
from robot.manual import parse as parse_arm

VIEWS = ("eyes", "gripper", "outside", "overhead", "god")         # ("god": walking around in the room)
FRESH = 0.35                                          # s; a ticket older than this moves nothing
GREEN, GREY, ORANGE, PINK, WHITE, BLUE = (66, 228, 160), (150, 165, 180), (255, 170, 60), (255, 70, 170), (240, 246, 252), (90, 170, 255)


def words(kind: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", kind).lower()


def depth_image(left, right, baseline):
    """What the robot's two head cameras make of it: near is red, far is blue, black is unknown."""
    fwd, up = (0, 1, 0), (0, 0, 1)
    z = stereo.depth(left, right, (np.zeros(3), fwd, up), (np.array([baseline, 0, 0]), fwd, up))
    known = np.isfinite(z)
    t = np.log(np.clip(np.where(known, z, 4), 0.25, 4) / 0.25) / math.log(16)
    pic = cv2.applyColorMap((225 - 198 * t).astype(np.uint8), cv2.COLORMAP_TURBO)
    pic[~known] = 0
    return cv2.imencode(".jpg", pic)[1].tobytes()


class Headset:
    def __init__(self, session, profile="smooth", mirror=Mirror) -> None:
        """`mirror(room, profile)`: the copy of the room that is drawn for the headset (tests pass a fake)."""
        if profile not in PROFILES:
            raise ValueError("unknown picture quality")
        self.session, self.profile, self.make_mirror = session, profile, mirror
        self.lock = threading.Lock()
        self.mirror = self.room = None
        self.viewer = None
        self.manual = False                           # whether this headset has taken over
        self.dragging = None                          # (id, how far along the beam, when last moved)
        self.said = None                              # (what rearranging said, when)
        self.owner = self.view = None
        self.tickets: list = []                       # the last two pictures' (a movement needs one of them)
        self.turn, self.line, self.next = threading.Condition(), None, 0
        self.sent = self.last = 0.0
        self.serials = None                           # (pick, stop) as last seen
        self.depth, self.worker, self.due = None, ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth"), 0.0
        self.pending = None
        self.packet = None                            # the last one, to show while a room loads
        self.loading = self.closed = False
        self.preparing = threading.Lock()
        self.times: list = []
        self.told = 0.0                               # when the app's window last got a picture
        self.film = None                              # the headset that gets H.264 pictures, each needing the one before

    # --- keeping up with the app -----------------------------------------------------------------
    def prepare(self) -> None:
        """Load the room that is open in the app (takes some seconds)."""
        with self.preparing:
            room = self.session.snapshot()["room"]
            if room is None or room == self.room or self.closed:
                return
            if self.mirror is None:
                mirror = self.make_mirror(room, self.profile)
                if self.closed:                       # switched off meanwhile: leave no renderer behind
                    mirror.stop()
                    return
                # What people see, at the best quality: not through the robot's camera model (robot/camera_model.py),
                # not even when they look through its eyes.
                mirror.camera_effects = False
                self.mirror = mirror
            else:
                self.mirror.reset(room)
            self.room, self.viewer = room, None

    def _follow(self, state) -> None:
        m = self.mirror
        m.x, m.z, m.yaw = state["x"], state["z"], state["yaw"]
        m.d.qpos[:] = state["qpos"]
        m.horizon = self.session.c.horizon
        m._show()
        m._sync_objects()

    def _steer(self, axes, command, dt, look) -> None:
        """Somebody has taken over, and the robot is idle: the controllers move it."""
        hands, basis = self.session.manual(), None
        if look and self.viewer is not None and self.viewer.world is not None:
            # Standing next to it, its hand goes where theirs goes in the room, whichever way it faces.
            t = math.radians(self.session.c.yaw)
            basis = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]]) @ self.viewer.world
        if hands.step(dt, *axes, command, basis):
            self.session.steered()

    # --- one picture ---------------------------------------------------------------------------------
    def frame(self, req, order=None) -> bytes:
        """`order`: (line, number) of the request on the bridge; they are taken strictly in that order, as each H.264
        picture needs the one before."""
        if order is not None:
            with self.turn:
                line, n = order
                if line != self.line:                 # a new connection counts from 0
                    self.line, self.next = line, n
                self.turn.wait_for(lambda: self.next >= n, 2.0)
        done = []

        def next_one():                               # as soon as this one is being drawn
            if order is not None and not done:
                done.append(1)
                with self.turn:
                    self.next = max(self.next, order[1] + 1)
                    self.turn.notify_all()
        try:
            return self._frame(req, next_one)
        finally:
            next_one()

    def _frame(self, req, next_one=lambda: None) -> bytes:
        if not isinstance(req, dict) or req.get("view") not in VIEWS:
            raise ValueError("unknown view")
        client, view = req.get("client"), req["view"]
        if not isinstance(client, str) or not 1 <= len(client) <= 64:
            raise ValueError("who is asking?")
        axes = [req.get(k, 0) for k in ("drive", "turn", "tilt")]
        if not all(type(a) in (int, float) and -1 <= a <= 1 for a in axes):
            raise ValueError("bad stick position")
        look = controls(req.get("observer", {})) if view == "god" else None
        command = parse_arm(req["arm"]) if "arm" in req else None
        manual = req.get("manual") is True
        if not manual and (command is not None or any(axes)):
            raise ValueError("take over first")
        with self.lock:
            now = time.monotonic()
            if self.owner and self.owner != client and now - self.sent < 1.5:
                raise PermissionError("another headset is connected")
            if manual != self.manual:
                self.manual = manual
                self.session.take_over(manual)
            s = self.session.snapshot()
            if self.loading or s["phase"] == "loading" or s["room"] != self.room or self.mirror is None:
                return self._wait_for_room(client, s)
            same = self.owner == client and req.get("ticket") in self.tickets
            dt = min(0.1, now - self.last) if same and now - self.sent < FRESH else 0.0
            if self.view != view:
                dt, command = 0.0, None
            if not dt:
                axes = [0.0] * 3
            self.last = now
            fingers = None
            got = self.session.sim.acquire(blocking=False)                 # nobody else is moving the robot?
            try:
                mine = got and self.session.snapshot()["phase"] == "ready"
                if mine:
                    c = self.session.c
                    if manual:
                        self._steer(axes, command, dt, look)
                    fingers = self.session.manual().readings()
                    state = self.session.live.state_of(c)
                else:
                    state = self.session.live.now()
            finally:
                if got:
                    self.session.sim.release()
            if state is not None and state["qpos"].shape == self.mirror.d.qpos.shape:
                self._follow(state)
            marks, hover, reach = [], None, None
            if look:
                if self.viewer is None or self.owner != client:
                    self.viewer = Observer(self.mirror)
                self.viewer.update(self.mirror, look, dt)
                marks, hover, reach = self._room_marks(s, look)
                self._clicks(client, look, None if manual else hover, s, manual)
            # X-ray (button B): the room dimmed, and over it what the robot believes as a 3D model (gui/belief.py); the
            # panel shows its own depth picture once it has taken one, else what its two head cameras make of the room.
            xray = req.get("depth") is True
            mine_depth = self.session.picture("depth") if xray and "depth" in s["pics"] else None
            model = (self.session.belief.scene() or False) if xray else None
            film = None
            if req.get("film") == "h264":
                film = "next" if self.film == client and req.get("whole") is not True else "whole"
            self.film = client if film else None
            job, depth = self._pictures(view, xray and mine_depth is None, marks, film, now - self.told > 0.035, model)
            self.times = [t for t in self.times if now - t < 2.0] + [now]
            q = self.mirror.real_arm()
            head = dict(
                scene=self.room, view=view, stereo=True, film=film, live=not mine, monitor=False, arm=fingers, depth=depth,
                quality=PROFILES[self.profile][1], pixels=PROFILES[self.profile][0], reach=reach,
                depth_title="ROBOT'S DEPTH" if mine_depth else "HEAD CAMERAS",
                depth_note=("from its depth model" if mine_depth else "0.25 m   →   4 m+") if model else "Nothing seen yet in this job",
                hover=hover and dict(name=hover["name"], ok=hover["ok"], kind=hover.get("kind")), holding=bool(s["holding"]),
                status=fingers["status"] if manual and fingers else "ready", manual=manual, task=self._says(s, hover), coverage=self._says(s, hover),
                data=dict(x=self.mirror.x, z=self.mirror.z, yaw=self.mirror.yaw, pitch=self.mirror.horizon,
                          lift=float(q["q"][0]), gap=q["open"] * 1000) if req.get("data") is True else {})
            self.owner, self.view = client, view
            self.tickets = (self.tickets + [secrets.token_hex(12)])[-2:]       # (two pictures may be on their way)
            head["ticket"] = self.tickets[-1]
            robot = [round(v, 4) for v in (self.mirror.x, self.mirror.z, self.mirror.yaw % 360)]
            mirror = self.mirror
        # Packed while the next one is drawn: outside the lock. (The bridge keeps the pictures in their order.)
        next_one()
        packed, shown = mirror.camera.finish(job)
        if mine_depth:
            head["depth"], depth = True, True
        images = packed + ([mine_depth or self.depth] if depth else [])
        if shown:                                     # the app's window shows along
            self.told = now
            self.session.live.guest(shown, robot)
        return self._pack(head, images, now)

    def _pack(self, head, images, began) -> bytes:
        head.update(sizes=[len(i) for i in images], host_ms=round(1000 * (time.monotonic() - began), 1))
        self.packet = head, images
        raw = json.dumps(head, allow_nan=False).encode()
        self.sent = time.monotonic()
        return b"".join((len(raw).to_bytes(4, "big"), raw, *images))

    def _wait_for_room(self, client, s) -> bytes:
        """The app is opening another room: show the last picture, and load that room here too."""
        if not self.loading and s["phase"] != "loading" and s["room"]:
            self.loading = True

            def load():
                try:
                    self.prepare()
                finally:
                    self.loading = False
            threading.Thread(target=load, daemon=True, name="headset: load room").start()
        if self.packet is None:
            raise RuntimeError("no room is open in the app")
        time.sleep(0.1)
        head, images = self.packet
        if head["film"]:                              # (a film can't be shown twice: only the words are new)
            images = []
        says = f"Loading {s['room'] or 'the room'}"
        self.owner, self.tickets = client, self.tickets[-1:] + [secrets.token_hex(12)]
        return self._pack({**head, "ticket": self.tickets[-1], "live": True, "arm": None, "task": says, "coverage": says,
                                                 "hover": None, "reach": None, "depth": False}, images, time.monotonic())

    # --- pointing --------------------------------------------------------------------------------------
    def _room_marks(self, s, look):
        """What to draw into the room: what is pointed at, and what the robot has in mind."""
        marks, hover, reach = [], None, None
        room = self.session.room or {}
        things = {t["id"] for t in room.get("targets", []) if t["can_grab"]}
        kinds = {m["id"]: m["kind"] for m in room.get("movables", [])}
        if self.dragging is not None:                 # being carried: where it will go
            start, way = self.viewer.beam
            at = (start + way * self.dragging[1])[:2] + self.dragging[3]
            marks.append(("ring", (at[0], at[1], self.mirror.top_at(at[0], at[1], 2.4)), BLUE, 0.12))
        if self.viewer.beam is not None:
            o, at, reach = pointed_at(self.mirror, *self.viewer.beam, things)
            if o is not None:
                can = o["id"] in things
                hover = dict(id=o["id"], name=words(o["type"]), ok=can, kind=kinds.get(o["id"]), at=at)
                if not can and hover["kind"]:
                    marks.append(("ring", at, BLUE, max(0.06, min(0.4, o["size"][:2].max() * 0.6))))
                if can:
                    marks += [("ring", at, GREEN if s["phase"] == "ready" else GREY, max(0.05, o["size"].max() * 0.65)),
                              ("text", at + [0, 0, o["size"][2] / 2 + 0.10], WHITE, words(o["type"]))]
            if not (hover and hover["ok"]):
                marks.append(("dot", at, GREY, 0.008))
        if s["phase"] == "running":
            for x, z, what in s["spots"]:             # everywhere it could stand to pick the thing up
                if in_sight(self.mirror, self.viewer.centre, (x, z, 0.02)):
                    marks.append(("hint" if what == "guess" else "dot", (x, z, 0.02),      # (hint: floor not seen yet)
                                  {"good": GREEN, "guess": GREEN, "tried": ORANGE}.get(what, GREY), 0.02))
            for p in s["pins"]:                       # where GPT thinks it is worth looking
                x, z = p["at"][:2]
                marks += [("line", [(x, z, 0.0), (x, z, 1.5)], ORANGE if p["open"] else GREY),
                          ("text", (x, z, 1.56), WHITE, f"{p['what']} {p['chance']}%")]
            if s["aim"]:
                o = next((o for o in self.mirror.objects if o["id"] == s["aim_id"]), None)
                if o is not None:
                    marks.append(("ring", o["pos"], PINK, max(0.06, o["size"].max() * 0.7)))
        return marks, hover, None if reach is None else round(reach, 3)

    def _clicks(self, client, look, hover, s, manual) -> None:
        was, self.serials = self.serials, (client, look["pick"], look["stop"])
        self._carry(look, hover)
        if was is None or was[0] != client:
            return
        try:
            if look["stop"] != was[2] and s["phase"] == "running":
                self.session.stop()
            elif look["pick"] != was[1] and hover and hover.get("kind") == "open" and not hover["ok"]:
                self.said = self.session.rearrange({"id": hover["id"], "open": True}), time.monotonic()
            elif look["pick"] != was[1] and s["phase"] == "ready" and not manual:
                if s["holding"]:
                    self.session.ask_put_back()
                elif hover and hover["ok"]:
                    self.session.ask_grab(hover["id"])
        except ValueError:
            pass                                      # (somebody at the PC was faster)

    def _carry(self, look, hover) -> None:
        """Holding the grip on something movable carries it along the beam; letting go puts it down there."""
        now = time.monotonic()
        if look["hold"] and self.dragging is None and hover and hover.get("kind") == "move" and not hover["ok"] \
                and self.viewer.beam is not None:
            start, way = self.viewer.beam
            far = float(np.linalg.norm(hover["at"] - start))
            # Held where the beam meets it: it keeps that offset (else it jumps the moment it is taken, as the beam
            # points at its top and not at its middle).
            self.dragging = hover["id"], far, 0.0, np.asarray(hover["at"])[:2] - (start + way * far)[:2]
        if self.dragging is None:
            return
        oid, far, last, offset = self.dragging
        start, way = self.viewer.beam if self.viewer.beam is not None else (None, None)
        if start is not None and (not look["hold"] or now - last > 0.25):   # (not more often: each one is a jump)
            to = (start + way * far)[:2] + offset
            try:
                self.said = self.session.rearrange({"id": oid, "x": float(to[0]), "z": float(to[1])}), now
            except ValueError:
                pass
            self.dragging = oid, far, now, offset
        if not look["hold"]:
            self.dragging = None

    def _says(self, s, hover) -> str:
        if self.said and time.monotonic() - self.said[1] < 2 and self.said[0] not in ("done",):
            return self.said[0].capitalize()
        if s["manual"]:
            after = f"then on with the {s['waits']}" if s["waits"] else "automatic again"
            return "Stopping" if s["phase"] == "running" else \
                f"You steer{', holding the ' + s['in_hand'] if s['in_hand'] else ''} · Press left stick: {after}"
        if s["phase"] == "running":
            doing = "Waiting for GPT" if s["waiting_for_gpt"] else (s["status"] or "starting").capitalize()
            return f"{doing} · Left grip: stop"
        if s["holding"]:
            return f"Holding the {s['holding']} · Trigger: put it back"
        if hover and hover["ok"]:
            return f"{hover['name'].capitalize()} · Trigger: pick it up"
        if self.dragging is not None:
            return "Let go of the grip to put it down"
        if hover and hover.get("kind") == "move":
            return f"{hover['name'].capitalize()} · Hold the grip: move it"
        if hover and hover.get("kind") == "open":
            return f"{hover['name'].capitalize()} · Trigger: open or shut"
        o = s["outcome"]
        if o and o.get("drill") == "grab" and time.time() - o.get("at", 0) < 8:
            return o["title"]
        return f"{hover['name'].capitalize()} · can't be picked up" if hover else "Point at something"

    # --- cameras -------------------------------------------------------------------------------------------
    def _shots(self, view) -> list:
        c = self.mirror
        if view == "god":
            return [c.camera.rgb_part(*pose, self.viewer.window) for pose in
                    (self.viewer.eyes if len(self.viewer.eyes) == 2 else self.viewer.eyes * 2)]
        if view == "eyes":
            return [c.camera.rgb(*c._axes()), c.head_right_image()]
        if view == "gripper":                         # (this near, eyes as far apart as ours would squint)
            apart = 0.018
            pos, fwd, up = (c.to_world(v, n == 0) for n, v in enumerate(arm.camera(c.real_arm()["q"])))
        else:
            apart = 0.064
            pos, fwd, up = c.outside_view() if view == "outside" else \
                (np.array([c.x, c.z, 2.15]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]))
        right = np.cross(fwd, up)
        aside = right * apart / 2 / np.linalg.norm(right)
        return [c.camera.rgb(np.asarray(pos) + d, fwd, up) for d in (-aside, aside)]

    def _pictures(self, view, want_depth, marks, film, window, xray=None):
        """Draws now: (ticket for camera.finish, whether a depth picture comes along)."""
        c, pair = self.mirror, None
        if want_depth and self.pending is None and time.monotonic() >= self.due:
            pair = "main" if view == "eyes" else "extra"
        c.camera.collecting = True
        try:
            shots = self._shots(view) + (self._shots("eyes") if pair == "extra" else [])
        finally:
            c.camera.collecting = False
        job, small = c.camera.start(shots, pair, marks, film, SIZE if window else None, xray)
        if small is not None:
            self.due = time.monotonic() + 0.15        # (never more than one at a time)
            self.pending = self.worker.submit(depth_image, *small, c.HEAD_PAIR)
        if self.pending is not None and (self.depth is None or self.pending.done()):
            self.depth, self.pending = self.pending.result(), None
        return job, want_depth

    def rate(self) -> dict | None:
        """Pictures per second, if a headset is looking."""
        now = time.monotonic()
        if now - self.sent > 2.0:
            return None
        return dict(fps=round(sum(now - t < 2.0 for t in self.times) / 2))

    def close(self) -> None:
        self.closed = True
        with self.lock:
            self.worker.shutdown(wait=False)
            if self.mirror is not None:
                self.mirror.stop()
