"""The headset joins the app's own robot (gui/session.py): there is one robot and one room, on the screen and in VR.

  look      walk around in the room, or look through the robot's cameras
  point     the trigger says WHICH thing; how to get there and pick it up is the robot's business (robot/drills.py:
            grab). What GPT does with a box, the person does here by pointing.
  steer     while the robot has nothing to do: drive it, or move its arm by hand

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
from quest.manipulator import Manipulator
from quest.manipulator import parse as parse_arm
from quest.observer import Observer, controls, in_sight, pointed_at
from quest.render import PROFILES, Mirror
from robot import arm, stereo

VIEWS = ("eyes", "gripper", "outside", "overhead", "god")         # ("god": walking around in the room)
FRESH = 0.35                                          # s; a ticket older than this moves nothing
GREEN, GREY, ORANGE, PINK, WHITE = (66, 228, 160), (150, 165, 180), (255, 170, 60), (255, 70, 170), (240, 246, 252)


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
        self.viewer = self.hands = None
        self.owner = self.ticket = self.view = None
        self.sent = self.last = 0.0
        self.serials = None                           # (pick, stop) as last seen
        self.depth, self.worker, self.due = None, ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth"), 0.0
        self.pending = None
        self.packet = None                            # the last one, to show while a room loads
        self.loading = False
        self.times: list = []
        self.window = ThreadPoolExecutor(max_workers=1, thread_name_prefix="window")
        self.shown = None

    # --- keeping up with the app -----------------------------------------------------------------
    def prepare(self) -> None:
        """Load the room that is open in the app (takes some seconds)."""
        room = self.session.snapshot()["room"]
        if room is None or room == self.room:
            return
        if self.mirror is None:
            self.mirror = self.make_mirror(room, self.profile)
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

    def _steer(self, c, req, command, dt) -> bool:
        """The robot is idle: the controllers move it. True if something was in the way."""
        if self.hands is None or self.hands.c is not c:
            self.hands = Manipulator(c)
        moved, blocked = self.hands.step(command, dt), False
        drive, turn, tilt = (float(req.get(k, 0)) for k in ("drive", "turn", "tilt"))
        if dt and (drive or turn or tilt) and command is None and req.get("held") is True:
            if not self.hands.folded():
                return True
            c.yaw = (c.yaw + turn * 65 * dt) % 360
            c.horizon = min(60.0, max(-30.0, c.horizon + tilt * 45 * dt))
            a, d = math.radians(c.yaw), drive * 0.4 * dt
            try:
                c.place(c.x + d * math.sin(a), c.z + d * math.cos(a), c.yaw)
            except ValueError:
                blocked = True
            moved = True
        if moved:
            c._place_base()
            self.session.steered()
        return blocked

    # --- one picture ---------------------------------------------------------------------------------
    def frame(self, req) -> bytes:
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
        if command is not None and (look or any(axes) or req.get("held") is not True):
            raise ValueError("the arm is moved on its own")
        with self.lock:
            now = time.monotonic()
            if self.owner and self.owner != client and now - self.sent < 1.5:
                raise PermissionError("another headset is connected")
            s = self.session.snapshot()
            if self.loading or s["phase"] == "loading" or s["room"] != self.room or self.mirror is None:
                return self._wait_for_room(client, s)
            same = self.owner == client and self.ticket and req.get("ticket") == self.ticket
            dt = min(0.1, now - self.last) if same and now - self.sent < FRESH else 0.0
            if self.view != view:
                dt, command = 0.0, None
            self.last, self.ticket = now, None
            blocked, fingers = False, None
            got = self.session.sim.acquire(blocking=False)                 # nobody else is moving the robot?
            try:
                mine = got and self.session.snapshot()["phase"] == "ready"
                if mine:
                    c = self.session.c
                    blocked = self._steer(c, req if not look else {}, command, dt)
                    fingers = self.hands.readings()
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
                self._clicks(client, look, hover, s)
            images, depth = self._pictures(view, req.get("depth") is True, marks)
            self.times = [t for t in self.times if now - t < 2.0] + [now]
            q = self.mirror.real_arm()
            head = dict(
                scene=self.room, view=view, stereo=True, live=not mine, monitor=False, arm=fingers, depth=depth,
                quality=PROFILES[self.profile][1], pixels=PROFILES[self.profile][0], reach=reach,
                hover=hover and dict(name=hover["name"], ok=hover["ok"]), holding=bool(s["holding"]),
                status="blocked" if blocked else "ready", task=self._says(s, hover), coverage=self._says(s, hover),
                data=dict(x=self.mirror.x, z=self.mirror.z, yaw=self.mirror.yaw, pitch=self.mirror.horizon,
                          lift=float(q["q"][0]), gap=q["open"] * 1000) if req.get("data") is True else {})
            self._to_window(images[0])
            return self._pack(client, view, head, images, now)

    def _to_window(self, jpeg) -> None:
        """The app's window shows along (its live view has a fixed size)."""
        if self.shown is not None and not self.shown.done():
            return
        robot = [round(v, 4) for v in (self.mirror.x, self.mirror.z, self.mirror.yaw % 360)]

        def show():
            pic = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            n = pic.shape[0]
            w, h = SIZE
            cut = round(n * (1 - h / w) / 2)
            pic = cv2.resize(pic[cut:n - cut], (w, h), interpolation=cv2.INTER_AREA)
            self.session.live.guest(cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), robot)
        self.shown = self.window.submit(show)

    def _pack(self, client, view, head, images, began) -> bytes:
        self.owner, self.view, self.ticket = client, view, secrets.token_hex(12)
        head.update(ticket=self.ticket, sizes=[len(i) for i in images], host_ms=round(1000 * (time.monotonic() - began), 1))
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
        says = f"Loading {s['room'] or 'the room'}"
        return self._pack(client, head["view"], {**head, "live": True, "arm": None, "task": says, "coverage": says,
                                                 "hover": None, "reach": None}, images, time.monotonic())

    # --- pointing --------------------------------------------------------------------------------------
    def _room_marks(self, s, look):
        """What to draw into the room: what is pointed at, and what the robot has in mind."""
        marks, hover, reach = [], None, None
        things = {t["id"] for t in (self.session.room or {}).get("targets", []) if t["can_grab"]}
        if self.viewer.beam is not None:
            o, at, reach = pointed_at(self.mirror, *self.viewer.beam, things)
            if o is not None:
                can = o["id"] in things
                hover = dict(id=o["id"], name=words(o["type"]), ok=can)
                if can:
                    marks += [("ring", at, GREEN if s["phase"] == "ready" else GREY, max(0.05, o["size"].max() * 0.65)),
                              ("text", at + [0, 0, o["size"][2] / 2 + 0.10], WHITE, words(o["type"]))]
            if not (hover and hover["ok"]):
                marks.append(("dot", at, GREY, 0.008))
        if s["phase"] == "running":
            for x, z, what in s["spots"]:             # everywhere it could stand to pick the thing up
                if in_sight(self.mirror, self.viewer.centre, (x, z, 0.02)):
                    marks.append(("dot", (x, z, 0.02), {"good": GREEN, "tried": ORANGE}.get(what, GREY), 0.02))
            for p in s["pins"]:                       # where GPT thinks it is worth looking
                x, z = p["at"][:2]
                marks += [("line", [(x, z, 0.0), (x, z, 1.5)], ORANGE if p["open"] else GREY),
                          ("text", (x, z, 1.56), WHITE, f"{p['what']} {p['chance']}%")]
            if s["aim"]:
                o = next((o for o in self.mirror.objects if o["id"] == s["aim_id"]), None)
                if o is not None:
                    marks.append(("ring", o["pos"], PINK, max(0.06, o["size"].max() * 0.7)))
        return marks, hover, None if reach is None else round(reach, 3)

    def _clicks(self, client, look, hover, s) -> None:
        was, self.serials = self.serials, (client, look["pick"], look["stop"])
        if was is None or was[0] != client:
            return
        try:
            if look["stop"] != was[2] and s["phase"] == "running":
                self.session.stop()
            elif look["pick"] != was[1] and s["phase"] == "ready":
                if s["holding"]:
                    self.session.ask_put_back()
                elif hover and hover["ok"]:
                    self.session.ask_grab(hover["id"])
        except ValueError:
            pass                                      # (somebody at the PC was faster)

    def _says(self, s, hover) -> str:
        if s["phase"] == "running":
            doing = "Waiting for GPT" if s["waiting_for_gpt"] else (s["status"] or "starting").capitalize()
            return f"{doing} · Left grip: stop"
        if s["holding"]:
            return f"Holding the {s['holding']} · Trigger: put it back"
        if hover and hover["ok"]:
            return f"{hover['name'].capitalize()} · Trigger: pick it up"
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

    def _pictures(self, view, want_depth, marks):
        c, pair = self.mirror, None
        if want_depth and self.pending is None and time.monotonic() >= self.due:
            pair = "main" if view == "eyes" else "extra"
        c.camera.collecting = True
        try:
            shots = self._shots(view) + (self._shots("eyes") if pair == "extra" else [])
        finally:
            c.camera.collecting = False
        images, small = c.camera.batch(shots, pair, marks)
        if small is not None:
            self.due = time.monotonic() + 0.15        # (never more than one at a time)
            self.pending = self.worker.submit(depth_image, *small, c.HEAD_PAIR)
        if self.pending is not None and (self.depth is None or self.pending.done()):
            self.depth, self.pending = self.pending.result(), None
        if want_depth:
            images = [*images, self.depth]
        return images, want_depth

    def rate(self) -> dict | None:
        """Pictures per second, if a headset is looking."""
        now = time.monotonic()
        if now - self.sent > 2.0:
            return None
        return dict(fps=round(sum(now - t < 2.0 for t in self.times) / 2))

    def close(self) -> None:
        with self.lock:
            self.worker.shutdown(wait=False)
            self.window.shutdown(wait=False)
            if self.mirror is not None:
                self.mirror.stop()
