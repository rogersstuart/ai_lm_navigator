"""The app's engine room: ONE thread owns the simulator and does what the screen asks for, in order
(load a room, show a starting spot, run the robot). The web server only drops requests in the queue
and reads `snapshot()`.

What a person sees here (floor plan, where the target is, the referee's verdict) goes to the screen
only. The robot and GPT get exactly what `agent.py` gives them.
"""

from __future__ import annotations

import io
import math
import os
import queue
import re
import threading
import time
import traceback
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from gui.belief import Belief
from gui.live import Film, LiveView
from gui.runlog import RUNS, LoggedClient, RunLog, explain
from robot.targets import accepted_types

PX = 640


KEY_FILE = Path("~/.config/ai_lm_navigator/openai_key").expanduser()       # outside the project folder


class Stopped(Exception):
    """The person pressed Stop."""


def rooms_on_disk() -> list[str]:
    from robot.mujoco_sim import scenes_dir
    names = [p.name.removesuffix("_physics.xml") for p in
             (scenes_dir() / "scenes" / "ithor").glob("*_physics.xml")]
    return sorted(names, key=lambda n: (re.sub(r"\d+", "", n), int(re.sub(r"\D", "", n) or 0)))


def _jpeg(rgb, quality=85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _crop_map(img, margin=8):
    """The explored part of the robot's (mostly unexplored, hence grey) map, as a sharp square."""
    ys, xs = np.nonzero((img != 128).any(axis=2))
    if not len(ys):
        return img
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    r = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + margin
    p = np.pad(img, ((r, r), (r, r), (0, 0)), constant_values=128)[cy:cy + 2 * r, cx:cx + 2 * r]
    k = max(1, 420 // p.shape[0])
    return p.repeat(k, axis=0).repeat(k, axis=1)


def verdict(result: dict, goal: str, target: str) -> dict:
    """{"ok", "title", "detail"}: what happened, in plain words. The simulator is the referee."""
    really, claimed, ok = result.get("really"), result["claimed"], result["success"]
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", target).lower()
    looks = f"{result['steps']} look{'s' if result['steps'] != 1 else ''}"
    if goal == "grab" and ("really" in result or claimed):
        if claimed and ok:
            return dict(ok=True, title=f"Picked up the {words}", detail="Confirmed: it is in the gripper.")
        if claimed:
            return dict(ok=False, title="It thinks it has it, but it doesn't",
                        detail=f"Nothing that counts as a {words} is in the gripper.")
        return dict(ok=False, title="Found it, but could not pick it up" if really in accepted_types(target)
                    else f"Went for the wrong thing: {really}", detail=f"Reason: {result['reason']}.")
    if claimed and ok:
        also = "" if really in (None, target) else f" (a {really.lower()}, which counts)"
        return dict(ok=True, title=f"Found the {words}", detail=f"Confirmed by the simulator{also}, after {looks}.")
    if claimed:
        return dict(ok=False, title="It pointed at the wrong thing",
                    detail=f"It says this is the {words}; it is really: {really or 'nothing in particular'}.")
    why = {"timeout": f"It used up its {looks} without finding it.",
           "searched everywhere": f"It ran out of places to look, after {looks}."}
    return dict(ok=False, title=f"Did not find the {words}", detail=why.get(result["reason"], result["reason"]))


class _Watch:
    """What run_episode talks to while the robot is working (see agent.run_episode)."""

    def __init__(self, session, client, log: RunLog, grab: bool) -> None:
        self.session, self.runlog, self.grab = session, log, grab
        self.client = LoggedClient(client, log, self.stand_still) if client else None
        self.agent, self.grabbing, self.grabber = None, False, None

    def check_stop(self) -> None:
        if self.session.stop_flag.is_set():
            raise Stopped

    def log(self, text) -> None:
        print(text)
        self.runlog.note(text)

    def show(self, **pics) -> None:
        self.check_stop()
        if "map" in pics:
            pics["map"] = _crop_map(pics["map"])
        self.session.publish(pics, self.agent)

    def believes(self, frame, grid, follower=None) -> None:
        """The robot's newest depth picture, its map and plan, for the headset's X-ray (gui/belief.py)."""
        self.session.belief.add(frame, grid, follower)

    def moved(self, seconds=None) -> None:
        """The controller reports a motion: play it, and wait for the one before."""
        live = self.session.live
        if self.grab and self.agent and self.agent.claim and not self.grabbing:
            self.grabbing = True                      # the arm is best seen from outside
            live.choose("outside")
        live.move(self.session.c, seconds, self.check_stop)

    def placed(self) -> None:
        """A drill has put the robot at the start of its next test."""
        self.grabbing = False
        self.session.fresh_start()

    def stand_still(self) -> None:
        """Before a sharp photo or a question to GPT: let the robot get there first."""
        self.session.live.drain(self.check_stop)
        self.check_stop()


class Session:
    def __init__(self, client_factory=None, runs=RUNS, key_file=KEY_FILE) -> None:
        """`client_factory(key)` -> OpenAI-like client (tests pass a scripted one)."""
        self.live = LiveView()
        self.make_client = client_factory or self._openai
        self.needs_key = client_factory is None
        self.key_file = key_file                      # readable by this user only; never in a log
        self.key = os.getenv("OPENAI_API_KEY") or self._saved_key()
        self.runs = runs
        self.c = None
        self.stop_flag = threading.Event()
        self._todo: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self.sim = threading.RLock()                  # whoever moves the robot holds this: a job, or the headset's controllers
        self.grabber = None                           # after a grab from the headset: knows how to put the thing back
        self.hands = None                             # robot/manual.py: somebody steers it
        self._steer_at = 0.0                          # when the keyboard last did
        self._now = self._interrupted = None          # the job it is doing / was doing when somebody took over: (what, ...)
        self.quest = None                             # quest/link.py, once switched on
        self.belief = Belief()                        # what the robot believes about the room (the headset's X-ray)
        self._questing = threading.Lock()
        self._pics: dict[str, bytes] = {}
        self._count = 0
        self.log: RunLog | None = None
        self.watch: _Watch | None = None
        self.live_on = True
        self.room: dict | None = None
        self._s = {"phase": "idle", "message": "", "room": None, "robot": None, "pins": [], "trail": [],
                   "status": "", "pics": {}, "sight": None, "spots": [], "results": [], "drill": None, "aim": None, "aim_id": None, "holding": None, "in_hand": None, "manual": False, "waits": None, "room_version": 0, "run": None, "outcome": None, "goal": None, "target": None}
        self.keeper = None                            # robot/keeper.py: the robot's map, from the moment a room is loaded
        threading.Thread(target=self._work, daemon=True, name="simulator").start()
        threading.Thread(target=self._mapping, daemon=True, name="mapping").start()

    @staticmethod
    def _openai(key):
        from openai import OpenAI
        return OpenAI(api_key=key, max_retries=4)

    def _saved_key(self) -> str | None:
        try:
            return self.key_file.read_text().strip() or None
        except OSError:
            return None

    # --- called by the web server -------------------------------------------------------
    def set_key(self, key: str) -> None:
        """Use and remember this API key; an empty one means forget it."""
        key = key.strip()
        if any(ch.isspace() for ch in key) or not key.isascii():
            raise ValueError("that does not look like an API key")
        if not key:
            self.key_file.unlink(missing_ok=True)
        else:
            self.key_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.key_file.unlink(missing_ok=True)
            with os.fdopen(os.open(self.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fh:
                fh.write(key)
        self.key = key or None

    def snapshot(self) -> dict:
        log = self.log
        waiting = bool(log and log.data["items"] and log.data["items"][-1].get("status") == "waiting")
        with self._lock:
            return {**self._s, "quest": self.quest.state() if self.quest else None, "waiting_for_gpt": waiting, "live_error": self.live.error, "live_on": self.live_on, "has_key": bool(self.key) or not self.needs_key,
                    "log_version": log.version if log else 0}

    def picture(self, name) -> bytes | None:
        with self._lock:
            return self._pics.get(name)

    def ask_load(self, room: str) -> None:
        if room not in rooms_on_disk():
            raise ValueError(f"{room} is not on this computer")
        self._claim("loading", f"Loading {room}")
        self._todo.put((self._load, (room,)))

    def ask_place(self, x, z, yaw) -> None:
        with self._lock:
            if self._s["phase"] != "ready" or self._s["manual"]:
                raise ValueError("wait until the robot is idle")
        self._todo.put((self._place, (float(x), float(z), float(yaw))))

    def ask_run(self, target: str, goal: str, start, max_steps=15, model=None, here=False) -> None:
        """`here`: from where the robot is now, with everything left as it is (else it is put at `start`)."""
        if not (self.key or not self.needs_key):
            raise ValueError("an OpenAI API key is needed")
        if goal not in ("identify", "grab"):
            raise ValueError("unknown goal")
        if not self.room or target not in {t["type"] for t in self.room["targets"]}:
            raise ValueError(f"there is no {target} in this room")
        start = tuple(float(v) for v in start)
        if len(start) != 3 or not all(map(math.isfinite, start)):
            raise ValueError("bad start position")
        steps = min(max(int(max_steps), 1), 60)
        self._claim("running", "Starting")
        self.stop_flag.clear()
        self._todo.put((self._run, (target, goal, start, steps, model or None, here)))

    def ask_sight(self, oid: str) -> None:
        """Work out from where on the floor a grabbing test of this object can start."""
        with self._lock:
            if self._s["phase"] != "ready" or not self.room or oid not in {t["id"] for t in self.room["targets"]}:
                raise ValueError("not now")
        self._todo.put((self._sight, (oid,)))

    def ask_drill(self, what: str, jobs=None, starts=2, live=True) -> None:
        """Test the gripper ("grab") or the driving ("drive") without GPT. `jobs` = [[object id, [x, z]]]
        or [[[x, z, yaw], [x, z]]]; without them, a whole batch: `starts` per object / routes."""
        if what not in ("grab", "drive") or not self.room:
            raise ValueError("unknown test")
        if jobs is not None:
            known = {t["id"] for t in self.room["targets"]}
            flat = [v for job in jobs for part in job if not isinstance(part, str) for v in part]
            if not jobs or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in flat) or \
                    any(len(job) != 2 or (what == "grab" and (job[0] not in known or len(job[1]) != 2))
                        or (what == "drive" and (len(job[0]) != 3 or len(job[1]) != 2)) for job in jobs):
                raise ValueError("that test does not make sense")
            jobs = [tuple(p if isinstance(p, str) else tuple(p) for p in job) for job in jobs]
        starts = min(max(int(starts), 1), 30)
        self._claim("running", "Starting")
        self.stop_flag.clear()
        self._todo.put((self._drill, (what, jobs, starts, bool(live))))

    def ask_grab(self, oid: str) -> None:
        """Pick this up, from where the robot is now (somebody pointed at it in the headset)."""
        if not self.room or oid not in {t["id"] for t in self.room["targets"] if t["can_grab"]}:
            raise ValueError("that can't be picked up")
        self._claim("running", "Starting")
        self.stop_flag.clear()
        self._todo.put((self._grab, (oid,)))

    def ask_put_back(self) -> None:
        if self.grabber is None:
            raise ValueError("there is nothing in the hand")
        self._claim("running", "Starting")
        self.stop_flag.clear()
        self._todo.put((self._put_back, ()))

    # --- rearranging the room ----------------------------------------------------------------------
    def rearrange(self, d) -> str:
        """Move something ({"id", "x", "z", "turn"}) or open / shut it ({"id", "open": true}); also in the middle of a job,
        to put obstacles in the robot's way. What happened, in words."""
        kinds = {m["id"]: m["kind"] for m in (self.room or {}).get("movables", [])}
        kind = kinds.get(d.get("id"))
        if kind is None:
            raise ValueError("that can't be moved")
        if d.get("open"):
            if kind != "open":
                raise ValueError("that does not open")
            change = {"id": d["id"], "open": True}
        else:
            values = [d.get(k, 0) for k in ("x", "z", "turn")]
            if kind != "move" or not all(type(v) in (int, float) and abs(v) < 100 for v in values):
                raise ValueError("bad place")
            change = dict(zip(("x", "z", "turn"), map(float, values)), id=d["id"])
        self.c.rearrange(change)
        if not self.sim.acquire(timeout=0.3):
            return "it happens between two of the robot's steps"
        try:
            if self.snapshot()["phase"] == "running":
                return "it happens between two of the robot's steps"
            done = self.c.apply_later()
            self.steered()
            self._room_changed()
            return done[-1] if done else "done"
        finally:
            self.sim.release()

    def _room_changed(self) -> None:
        """For the screen: the floor plan as the room is now (hold `sim`)."""
        c = self.c
        plan, box = c.floor_plan()
        where = {o["id"]: [float(v) for v in o["pos"]] for o in c.objects}
        with self._lock:
            self._pics["plan"] = _jpeg(plan, 90)
            for t in self.room["targets"] + self.room["movables"]:
                t["at"] = where.get(t["id"], t["at"])
            self.room.update(box=box, floor=sorted(c._free_cells()), version=self.room["version"] + 1, changes=c.changes)
            self._s["room_version"] = self.room["version"]

    # --- steering by hand -----------------------------------------------------------------------
    def take_over(self, on=True) -> None:
        """Somebody steers the robot themselves from now on. What it was doing is kept for hand_back."""
        with self._lock:
            if self._s["manual"] == on:
                return
            self._s["manual"], running = on, self._s["phase"] == "running"
        if not on:
            threading.Thread(target=self._hand_back, daemon=True, name="hand back").start()
        elif running:
            self._interrupted = self._now
            self._set(waits=self._now and self._now[1])
            self.stop()

    def _hand_back(self) -> None:
        """Automatic again: on with the job that was interrupted, from where the robot is now."""
        job, self._interrupted = self._interrupted, None
        self._set(waits=None)
        if job is None:
            return
        end = time.time() + 20
        while self.snapshot()["phase"] == "running" and time.time() < end:       # (it may still be stopping)
            time.sleep(0.1)
        try:
            what, name, *rest = job
            with self.sim:
                done = what == "grab" and self.c.held({o["type"] for o in self.c.objects}, only=rest[0])
            if done:
                self._set(outcome=dict(ok=True, title=f"You picked up the {name} yourself", detail="So that job is done.",
                                       drill="grab", at=time.time()))
            elif what == "grab":
                self.ask_grab(*rest)
            else:
                self.ask_run(*rest, here=True)
        except ValueError as e:
            self._set(message=str(e))

    def manual(self):
        """The one who moves the robot for somebody steering (hold `sim`)."""
        if self.hands is None or self.hands.c is not self.c:
            from robot.manual import Manual
            self.hands = Manual(self.c)
        return self.hands

    def steer(self, d) -> dict:
        """From the keyboard, some twenty times a second: {"drive", "turn", "tilt": -1..1, "arm": see robot/manual.py}."""
        from robot.manual import parse
        axes = [d.get(k, 0) for k in ("drive", "turn", "tilt")]
        if not all(type(a) in (int, float) and -1 <= a <= 1 for a in axes):
            raise ValueError("bad direction")
        command = parse(d["arm"]) if d.get("arm") else None
        now = time.monotonic()
        dt, self._steer_at = now - self._steer_at, now
        if not self.sim.acquire(timeout=0.2):        # (the robot may be taking a picture for its map: up to ~0.17 s)
            return {"ok": False}
        try:
            with self._lock:
                if self._s["phase"] != "ready" or not self._s["manual"]:
                    return {"ok": False}
            hands = self.manual()
            if hands.step(dt if dt < 0.3 else 0.0, *axes, command):
                self.steered()
            return {"ok": True, "arm": hands.readings()}
        finally:
            self.sim.release()

    def steered(self) -> None:
        """Somebody has moved the robot (they hold `sim`)."""
        c = self.c
        self.live.follow(c)
        held = None
        if c.arm()["open"] < 0.115 and not self.manual().folded():
            held = next((o for o in c.objects if o["size"].max() < 0.5 and c.held({o["type"]}, only=o["id"])), None)
        if self.grabber is not None and held is None:
            self._hand_empty()                        # let go of by hand
        name = None if held is None else re.sub(r"(?<=[a-z])(?=[A-Z])", " ", held["type"]).lower()
        with self._lock:
            self._s.update(robot=[c.x, c.z, c.yaw], outcome=None, in_hand=name)

    def ask_quest(self, on: bool, profile="smooth") -> None:
        """Let a Quest 3 join, or no longer."""
        with self._questing:                          # (two at once would leave one behind)
            old, self.quest = self.quest, None
            if old is not None:
                old.close()
            if on:
                from quest.link import QuestLink
                self.quest = QuestLink(self, profile)

    def stop(self) -> None:
        self.stop_flag.set()

    def _mapping(self) -> None:
        """Between jobs the robot still maps: a picture whenever it has been moved, turned or the room has changed.
        Only while nobody else moves it (a job maps by itself)."""
        while True:
            time.sleep(0.25)
            keeper = self.keeper
            if keeper is None or self._s["phase"] != "ready" or not keeper.due():
                continue
            try:
                # Holding the robot only for the picture and for adding it to the map, not while the depth model works:
                # somebody steering it would feel that.
                if not self.sim.acquire(blocking=False):
                    continue
                try:
                    if keeper is not self.keeper or self._s["phase"] != "ready":
                        continue
                    event, here = keeper.picture()
                finally:
                    self.sim.release()
                frame = keeper.depth_of(event)
                if not self.sim.acquire(timeout=0.5):
                    continue
                try:
                    if keeper is self.keeper and self._s["phase"] == "ready":     # (a job may have started meanwhile)
                        keeper.add(frame, here)
                finally:
                    self.sim.release()
            except Exception:                         # (never in anybody's way; it tries again after the next move)
                traceback.print_exc()
                keeper.noted()

    def close(self) -> None:
        self.stop_flag.set()
        self.ask_quest(False)
        self.live.close()
        if self.c is not None:
            self.c.camera.close()

    # --- shared state ---------------------------------------------------------------------
    def _claim(self, phase, message) -> None:
        with self._lock:
            if self._s["phase"] in ("loading", "running"):
                raise ValueError("the robot is busy")
            if self._s["manual"] and phase == "running":
                raise ValueError("somebody is steering the robot; hand it back first")
            self._s.update(phase=phase, message=message)

    def _set(self, **kw) -> None:
        with self._lock:
            self._s.update(kw)

    def publish(self, pics: dict, agent=None) -> None:
        """New pictures + where everything is, in one go, so the screen never mixes moments; shown when
        the live view has played the motion that led here."""
        jpg = {k: _jpeg(v) for k, v in pics.items()}
        new = {"robot": [self.c.x, self.c.z, self.c.yaw]}
        if agent is not None:
            new["status"] = str(agent.dbg.get("status", ""))
            new["spots"] = agent.dbg.get("spots") or []           # where it could stand to pick the thing up
            new["pins"] = [{"id": p.id, "what": p.what, "chance": round(p.chance), "open": p.open,
                            "kind": p.kind, "at": [float(v) for v in p.xz]} for p in getattr(agent, "pins", [])]

        def apply():
            with self._lock:
                s = self._s
                self._pics.update(jpg)
                self._count += 1                      # never reused, so no browser shows an old one
                s["pics"] = {**s["pics"], **{k: self._count for k in jpg}}
                s.update(new)
                if agent is not None and (not s["trail"] or math.dist(s["trail"][-1], new["robot"][:2]) > 0.05):
                    s["trail"] = s["trail"] + [new["robot"][:2]]
        self.live.at_arrival(apply)

    # --- the simulator thread ---------------------------------------------------------------
    def _work(self) -> None:
        while True:
            job, args = self._todo.get()
            if job == self._place and not self._todo.empty():
                continue                              # a newer request is already waiting
            try:
                with self.sim:
                    job(*args)
            except Exception as e:                    # keep the app alive; say what went wrong
                traceback.print_exc()
                self._set(phase="ready" if self.room else "error", message=explain(e))

    def _load(self, room) -> None:
        from robot.mujoco_sim import GRID, MujocoController
        from robot.mujoco_sim import scenes_dir
        self.room = None
        self._hand_empty()
        self._set(room=None, robot=None, pins=[], trail=[], outcome=None, status="", pics={})
        self.belief.clear()
        self.keeper = None
        self.live.load(scenes_dir() / "scenes" / "ithor" / f"{room}_physics.xml")      # side by side
        try:
            if self.c is None:
                self.c = MujocoController(room, PX, PX)
                self.c.camera.before = self.live.let_through
            else:
                self.c.reset(room)
        except Exception:
            if self.c is not None:
                self.c.camera.close()
            self.c = None                             # half-loaded: start afresh next time
            raise
        plan, box = self.c.floor_plan()
        self.room = {"name": room, "box": box, "grid": GRID, "floor": sorted(self.c._free_cells()),
                     "targets": self.c.targets(), "movables": self.c.movables(), "version": 0}
        self.room["same"] = {t["type"]: sorted(accepted_types(t["type"])) for t in self.room["targets"]}
        with self._lock:
            self._pics["plan"] = _jpeg(plan, 90)
        self.live.wait_loaded()
        from robot.keeper import MapKeeper
        self.keeper = MapKeeper(self.c)
        self.keeper.on_picture = self.belief.add
        self.keeper.look()                            # (it maps from the moment it is switched on)
        self._show_start()
        self._set(phase="ready", room=room, message="")

    def _show_start(self) -> None:
        self.live.choose("eyes")
        self.live.jump(self.c)
        self.publish({"camera": self.c.last_event.frame})

    def fresh_start(self) -> None:
        self._set(pins=[], trail=[], spots=[], status="", message="")
        self._show_start()

    def _hand_empty(self) -> None:
        self.grabber = None
        self._set(holding=None, aim_id=None, in_hand=None)

    def _place(self, x, z, yaw) -> None:
        self._hand_empty()
        self.c.reset(start=(x, z, yaw))
        self._set(outcome=None, pics={}, results=[], drill=None, aim=None)
        self.fresh_start()

    def _sight(self, oid) -> None:
        self._set(sight={"id": oid, "cells": self.c.view_spots(oid)})

    def _run(self, target, goal, start, max_steps, model, here=False) -> None:
        import agent as robot_agent
        self._now = "find", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", target).lower(), target, goal, start, max_steps, model
        log = RunLog(self.runs, room=self.room["name"], target=target, goal=goal, start=list(start))
        self.log = log
        self._set(run=log.id, outcome=None, pins=[], trail=[], goal=goal, target=target, pics={}, results=[],
                  drill=None, aim=None, status="getting ready", message="")
        self._hand_empty()

        def job():
            if not here:
                self.c.reset(start=start)
            self._show_start()
            watch = self._watch_robot(self.make_client(self.key), log, goal == "grab")
            args = Namespace(scene=self.room["name"], target=target, goal=goal, start=start, brain="poi",
                             here=here, model=model, max_steps=max_steps, depth="neural", depth_scale="ground",
                             localize=False, odom_noise=0.03, vo=False, smooth=False, substeps=1,
                             debug=False, verbose=False, trace=None)
            args.grid = self.keeper.grid              # (it starts from what it knows of this room)
            result, _ = robot_agent.run_episode(self.c, args, watch)
            self.keeper.noted()
            return verdict(result, goal, target)
        self._filmed(log, job)

    def _drill(self, what, jobs, starts, live) -> None:
        from robot import drills
        self._now = None
        single = jobs is not None and len(jobs) == 1
        log = RunLog(self.runs, room=self.room["name"], target={"grab": "GripperTest", "drive": "DrivingTest"}[what],
                     goal="test", start=None, drill=what)
        self.log = log
        self._hand_empty()
        self._set(run=log.id, outcome=None, pins=[], trail=[], goal="test", target=None, pics={}, results=[],
                  drill=what, aim=None, status="getting ready", message="")

        def job():
            todo = jobs or (drills.grab_plan if what == "grab" else drills.drive_plan)(self.c, starts)
            if not todo:
                return dict(ok=False, title="Nothing to test here", detail="No suitable object or route in this room.")
            watch = self._watch_robot(None, log, what == "grab", live)
            done = []
            for k, test in enumerate(todo):
                watch.check_stop()
                name = self._name(test[0]) if what == "grab" else "Route"
                self._set(aim=self._at(test[0]) if what == "grab" else list(test[1]))
                watch.log(f"Test {k + 1} of {len(todo)}: {name}")
                r = (drills.grab if what == "grab" else drills.drive)(self.c, *test, watch=watch, log=watch.log)
                self.live.drain(watch.check_stop)
                done.append(r)
                log.result(**r)
                self._set(results=[{q: d.get(q) for q in ("start", "goal", "ok", "what")} for d in done])
            good = sum(r["ok"] for r in done)
            if single:
                r = done[0]
                doing = f"picked up the {name.lower()}" if what == "grab" else "drove there"
                return dict(ok=r["ok"], title=doing.capitalize() if r["ok"] else
                            f"Could not {'pick up the ' + name.lower() if what == 'grab' else 'drive there'}",
                            detail=r["why"].capitalize() + ".")
            return dict(ok=good == len(done), title=f"{good} of {len(done)} worked", detail="See the table for each test.")
        self._filmed(log, job, live)

    def _grab(self, oid) -> None:
        from robot import drills
        name = self._name(oid)
        self._now = "grab", name.lower(), oid
        log = self.log = RunLog(self.runs, room=self.room["name"], target="PointedAt", goal="test", start=None, drill="grab")
        at = [float(v) for v in next(o["pos"] for o in self.c.objects if o["id"] == oid)[:2]]      # (it may have moved)
        self._set(run=log.id, outcome=None, pins=[], trail=[], goal="test", target=None, pics={}, results=[],
                  drill="grab", aim=at, aim_id=oid, status="getting ready", message="")

        def job():
            watch = self._watch_robot(None, log, True)
            if self.grabber is not None:
                self._let_go(watch)
            elif self._s["in_hand"]:
                return dict(ok=False, title=f"The {self._s['in_hand']} is still in its hand", drill="grab", at=time.time(),
                            detail="Take over and put it down first.")
            watch.log(f"Somebody pointed at: {name}")
            r = drills.grab(self.c, oid, watch=watch, log=watch.log, grid=self.keeper.grid)
            self.keeper.noted()
            self.live.drain(watch.check_stop)
            self.grabber = watch.grabber
            self._set(holding=name.lower() if r["ok"] else None,
                      results=[{q: r.get(q) for q in ("start", "goal", "ok", "what")}])
            log.result(**r)
            return dict(ok=r["ok"], title=f"Picked up the {name.lower()}" if r["ok"] else f"Could not pick up the {name.lower()}",
                        detail=r["why"].capitalize() + ".", drill="grab", at=time.time())
        self._filmed(log, job)
        self._set(aim_id=None)

    def _let_go(self, watch) -> None:
        g, self.grabber = self.grabber, None
        g.dbg["status"] = "putting it back"
        g.recorder.show, g.recorder.look = watch.show, None       # (this run's log, not the last one's)
        g.log = watch.log
        g.put_back()
        self._set(holding=None)

    def _put_back(self) -> None:
        self._now = None
        log = self.log = RunLog(self.runs, room=self.room["name"], target="PutBack", goal="test", start=None, drill="grab")
        self._set(run=log.id, outcome=None, pins=[], trail=[], goal="test", target=None, results=[], drill="grab",
                  aim=None, status="putting it back", message="")

        def job():
            watch = self._watch_robot(None, log, True)
            watch.grabbing = True
            self.live.choose("outside")
            self._let_go(watch)
            return dict(ok=True, title="Put it back", detail="", drill="grab", at=time.time())
        self._filmed(log, job)

    def _at(self, oid):
        return next(t["at"][:2] for t in self.room["targets"] if t["id"] == oid)

    def _name(self, oid):
        kind = next(t["type"] for t in self.room["targets"] if t["id"] == oid)
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", kind).capitalize()

    def _watch_robot(self, client, log, grab, live=True) -> _Watch:
        watch = self.watch = _Watch(self, client, log, grab)
        self.live_on = self.live.awake = live
        if live:
            self.c.on_motion, self.c.on_photo = watch.moved, watch.stand_still
        return watch

    def _filmed(self, log, job, live=True) -> None:
        """Do `job` (returns the outcome), film the live view, and report however it ends."""
        film = None
        try:
            if live:
                film = Film(log.dir / "video.mp4")
                self.live.sinks.append(film.add)
            outcome = job()
            self.live.drain(self.watch.check_stop if self.watch else lambda: None)
        except Stopped:
            outcome = dict(ok=None, title="Stopped", detail="You stopped this run.")
        except Exception as e:
            traceback.print_exc()
            outcome = dict(ok=False, title="The run broke off", detail=explain(e))
        self.c.on_motion = self.c.on_photo = None
        self.c.apply_later()
        if self.c.changes != self.room.get("changes", 0):
            self._room_changed()                      # (somebody rearranged it meanwhile)
        self.live.cut()
        if not live:
            self.live.jump(self.c)                    # it stood still meanwhile: show where things are now
        self.live_on = True
        if film:
            self._set(status="saving the video")
            try:
                time.sleep(0.2)                       # the last frame is still on its way
                self.live.sinks.remove(film.add)
                outcome["video"] = film.close()
            except Exception:                         # a lost video must not hide the result
                traceback.print_exc()
        log.finish(outcome)
        self._set(phase="ready", outcome=outcome, status="")
