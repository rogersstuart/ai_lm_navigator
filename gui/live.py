"""The smooth live view: a second, full-quality renderer that plays the robot's motion in real time.

The robot itself works in steps (drive 25 cm, look, think). Here each step is played as many small
sub-steps at a fixed, realistic speed, while the robot is already thinking about the next one. The
simulator waits for the playback, so it is never more than one motion (and LEAD) ahead, and the robot is never
shown moving faster than SPEED / TURN. Anything that should appear "when it gets there" (the pictures
the model works from, the pins) is queued behind the motion with `at_arrival`.

Frames are drawn a third of a second ahead, on a fixed 25 fps grid, and sent out at once, each stamped
with when to show it. The page keeps the time: whatever holds up this program for a moment (number
crunching, the graphics chip busy with the robot's own pictures) never shows.

For people only: nothing rendered here reaches the robot or GPT.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

SPEED, TURN = 0.45, 75.0                              # m/s and degrees/s: an unhurried home robot
SIZE = (960, 720)
EYES_FOV, OUTSIDE_FOV = 73.7, 62.0                    # vertical; the first is 90 degrees wide, as the robot's
FPS, AHEAD = 25, 8                                     # frames drawn before they are due
LEAD = 0.5                                            # s; how far ahead of the screen the robot may work
SMOOTH = 0.09                                         # s; rounds off the corners between sub-motions


@dataclass
class _Leg:
    start: float
    end: float
    to: dict                                          # see LiveView.state_of
    then: list = field(default_factory=list)


def _mix(a, b, u):
    out = {}
    for k in b:
        if k == "yaw":
            out[k] = a[k] + ((b[k] - a[k] + 180) % 360 - 180) * u
        elif isinstance(b[k], np.ndarray):
            out[k] = a[k] + (b[k] - a[k]) * u if a[k].shape == b[k].shape else b[k]
        else:
            out[k] = a[k] + (b[k] - a[k]) * u
    return out


def _same(a, b) -> bool:
    return all(np.allclose(a[k], b[k], atol=2e-4 if k != "yaw" else 0.02) for k in b)


class LiveView:
    def __init__(self, camera=None) -> None:
        """`camera`: something with load / stream / close (tests pass a fake)."""
        if camera is None:
            from robot.mujoco_render import SceneCamera
            camera = SceneCamera(*SIZE, EYES_FOV)
        self.camera, self.view, self.error = camera, "eyes", None
        self._cond = threading.Condition()
        self._legs: deque[_Leg] = deque()
        self._at = self._shown = None                 # state at the last finished leg / on screen
        self._base = None
        self._frames: deque = deque(maxlen=3 * AHEAD)  # (number, when to show it, what it shows, jpeg)
        self._job, self._loaded = None, threading.Event()
        self._last_push, self._work = None, 0.0       # the robot's thinking time per step
        self._dirty = False
        self.awake = False                            # keep drawing even when nothing moves: left
        # alone, the graphics chip dozes off and the next motion would start with a stutter
        self._count, self._cold = 0, False
        self._drawn_to = 0.0                          # the motion up to here is already drawn
        self.sinks: list = []                         # called with (jpeg, when to show it)
        self._guest_until = 0.0                       # see guest()
        threading.Thread(target=self._run, daemon=True, name="live view: draw").start()
        threading.Thread(target=self._arrive, daemon=True, name="live view: arrivals").start()

    # --- used by the simulator thread --------------------------------------------------------
    def load(self, xml) -> None:
        with self._cond:
            self._loaded.clear()
            self._legs.clear()
            self._at = self._shown = None
            self.error, self._job = None, xml
            self._cond.notify_all()

    def wait_loaded(self) -> None:
        self._loaded.wait()

    @staticmethod
    def state_of(c) -> dict:
        eye, fwd, up = c.outside_view()
        return {"x": c.x, "z": c.z, "yaw": c.yaw, "qpos": c.d.qpos.copy(), "eye": eye, "fwd": fwd, "up": up}

    def jump(self, c) -> None:
        """Be there at once: a new starting spot, not a motion."""
        base = c.m.body("base").mocapid[0], c.d.mocap_pos.copy(), c.d.mocap_quat.copy()
        with self._cond:
            self._flush()
            self._base, self._at, self._shown, self._dirty = base, self.state_of(c), None, True
            self._last_push = None
            self._cond.notify_all()

    def follow(self, c) -> None:
        """The robot is being steered by hand: it is simply where it is now."""
        with self._cond:
            if not self.error and self._at is not None:
                self._flush()
                self._at, self._dirty = self.state_of(c), True
                self._cond.notify_all()

    def guest(self, jpeg, robot) -> None:
        """Somebody is in the room with a headset on: show what they see, and draw nothing here meanwhile. Both at once
        is too much for one graphics chip."""
        now = time.monotonic()
        with self._cond:
            self._guest_until = now + 1.0
            self._count += 1
            self._frames.append((self._count, now, {"robot": robot, "view": "headset"}, jpeg))
            self._cond.notify_all()
        for sink in list(self.sinks):
            sink(jpeg, now)

    def now(self) -> dict | None:
        """Where everything is at this moment on the screen (see state_of), or None."""
        with self._cond:
            return self._state_at(time.monotonic()) if self._at is not None else None

    def move(self, c, seconds=None, check=lambda: None) -> None:
        """The robot (or, with `seconds`, its arm) has just moved to where `c` is now. Returns once the
        screen is about to start on this motion."""
        to, now = self.state_of(c), time.monotonic()
        with self._cond:
            if self.error or self._at is None:
                return
            last = self._legs[-1].to if self._legs else self._at
            if seconds is None:
                seconds = max(math.dist((to["x"], to["z"]), (last["x"], last["z"])) / SPEED,
                              abs((to["yaw"] - last["yaw"] + 180) % 360 - 180) / TURN)
                # Thinking slower than moving? Then drive a little slower rather than stop and go.
                if self._last_push is not None and now - self._last_push < 2.0:
                    self._work += 0.3 * (now - self._last_push - self._work)
                seconds = max(seconds, min(self._work * 1.05, 2 * seconds))
            begin = max(now, self._drawn_to, self._legs[-1].end if self._legs else now)
            leg = _Leg(begin, begin + seconds, to)
            self._legs.append(leg)
            self._cond.notify_all()
        self._wait(lambda: time.monotonic() >= leg.start - LEAD, check)
        self._last_push = time.monotonic()

    def cut(self) -> None:
        """The run is over (or was stopped): play no more."""
        with self._cond:
            self.awake = False
            if self._legs:
                self._at = self._legs[0].to
            self._flush()

    def at_arrival(self, fn) -> None:
        with self._cond:
            if self._legs and not self.error:
                self._legs[-1].then.append(fn)
                return
        fn()

    def drain(self, check=lambda: None) -> None:
        """Wait until everything has been played: the robot stands still."""
        if self._legs:
            self._wait(lambda: not self._legs, check)
            self._last_push = None

    def _wait(self, done, check) -> None:
        while not done() and not self.error:
            check()
            time.sleep(0.004)

    def let_through(self) -> None:
        """Called before the robot takes a picture: both use the same graphics chip, and while something
        moves on screen the live view goes first (its reserve must not run dry)."""
        end = time.monotonic() + 0.3
        while (self._legs and time.monotonic() > self._guest_until and self._drawn_to - time.monotonic() < (AHEAD - 3) / FPS and not self.error
               and time.monotonic() < end):
            time.sleep(0.002)

    def _flush(self) -> None:
        legs, self._legs = self._legs, deque()
        for leg in legs:
            for fn in leg.then:
                fn()

    # --- used by the web server ------------------------------------------------------------------
    def choose(self, view: str) -> None:
        with self._cond:
            if view != self.view:
                self.view, self._dirty = view, True
                self._cond.notify_all()

    def frames_after(self, seen: int, timeout: float) -> list:
        """[(number, when to show it, what it shows, jpeg)] newer than `seen`; [] after `timeout`.
        Times are time.monotonic()."""
        with self._cond:
            self._cond.wait_for(lambda: self._frames and self._frames[-1][0] > seen, timeout)
            return [f for f in self._frames if f[0] > seen]

    def close(self) -> None:
        with self._cond:
            self.error = "closed"
            self._cond.notify_all()
        self.camera.close()

    # --- the live thread ----------------------------------------------------------------------------
    def _state_at(self, t: float) -> dict:
        before = self._at
        for leg in self._legs:
            if t < leg.end:
                return _mix(before, leg.to, max(0.0, (t - leg.start) / max(leg.end - leg.start, 1e-6)))
            before = leg.to
        return before

    def _arrive(self) -> None:
        """Do what was to happen on arrival, when the motion has been shown."""
        while self.error != "closed":
            with self._cond:
                now = time.monotonic()
                while self._legs and self._legs[0].end <= now:
                    leg = self._legs.popleft()
                    self._at = leg.to
                    for fn in leg.then:
                        fn()
                self._cond.wait(max(0.001, self._legs[0].end - now) if self._legs else 0.5)

    def _run(self) -> None:
        pending = None
        while self.error != "closed":
            with self._cond:
                def busy():
                    return (self._at is not None and not self.error and self._loaded.is_set()
                            and (self.awake or self._dirty or pending or (self._legs and self._legs[-1].end > self._drawn_to)))
                if time.monotonic() < self._guest_until and not self._job and self.error != "closed":
                    pending, self._dirty = None, True # (so that its own picture is back when the guest has left)
                    self._cond.wait(0.1)
                    continue
                if not self._cond.wait_for(lambda: self._job or self.error == "closed" or busy(), 0.5):
                    continue
                job, self._job = self._job, None
            try:
                if job:
                    pending = None
                    self.camera.load(job)
                    self._cold = True
                    self._loaded.set()
                    continue
                if self.error:
                    continue
                spare = self._drawn_to - AHEAD / FPS - time.monotonic()
                if spare > 0:
                    time.sleep(spare)                 # far enough ahead
                pending = self._draw(pending)
            except Exception as e:                    # the robot carries on without a live view
                if self.error != "closed":
                    print(f"[live view] stopped: {e}")
                    with self._cond:
                        self.error = f"{type(e).__name__}: {e}"[:300]
                        self._flush()
                self._loaded.set()

    @staticmethod
    def _shot(s, base, view):
        """What the renderer needs to know to draw state `s`."""
        i, mp, mq = base[0], base[1].copy(), base[2].copy()
        a = math.radians(s["yaw"])
        mp[i], mq[i] = (s["x"], s["z"], 0), (math.cos(a / 2), 0, 0, -math.sin(a / 2))
        if view == "eyes":
            cam = (np.array([s["x"], s["z"], 1.576]), np.array([math.sin(a), math.cos(a), 0.0]),
                   np.array([0, 0, 1.0]), EYES_FOV)
        else:
            f = s["fwd"] / np.linalg.norm(s["fwd"])
            r = np.cross(f, [0, 0, 1.0])
            cam = (s["eye"], f, np.cross(r / np.linalg.norm(r), f), OUTSIDE_FOV)
        return (*cam, (s["qpos"], mp, mq))

    def _draw(self, pending):
        """Order the next frame, receive the previous one (the GPU works while we pack and send)."""
        now = time.monotonic()
        with self._cond:
            if self._at is None:
                return None
            due = self._drawn_to + 1 / FPS
            if due < now:                             # late. Standing still? Then build up a reserve
                due = now if self._legs else now + (AHEAD - 1) / FPS
            goal, view, base = self._state_at(due), self.view, self._base
            if self._shown is None:
                s = goal
            else:
                s = _mix(self._shown, goal, 1 - math.exp(-1 / FPS / SMOOTH))
                s = goal if _same(s, goal) else s
            self._shown, self._drawn_to = s, due
            at_rest = s is goal and not self._legs and not self._dirty and not self.awake
            self._dirty = s is not goal
        if self._cold:                                # both views once, unseen: the first time is slow
            self._cold = False
            for v in ("outside", "eyes", "outside", "eyes"):
                self.camera.stream(*self._shot(s, base, v))
        jpeg = self.camera.stream(*self._shot(s, base, view))
        if jpeg and pending:
            with self._cond:
                self._count += 1
                self._frames.append((self._count, *pending, jpeg))
                self._cond.notify_all()
            for sink in list(self.sinks):
                sink(jpeg, pending[0])
        about = {"robot": [round(s["x"], 4), round(s["z"], 4), round(s["yaw"] % 360, 2)], "view": view}
        # At rest, one more round collects the frame just ordered; then drawing can stop.
        return None if at_rest and pending else (due, about)


class Film:
    """Saves the live view as a video while it is being shown. Waiting (for GPT) is cut short."""

    FPS, IDLE = FPS, 1.0

    def __init__(self, path) -> None:
        import subprocess
        import imageio_ffmpeg
        self._p = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "mjpeg", "-framerate", str(self.FPS),
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self._last, self._due, self.frames = None, 0.0, 0
        self._lock = threading.Lock()

    def add(self, jpeg, due) -> None:
        with self._lock:
            if self._p is None:
                return
            if self._last is not None:
                for _ in range(round(min(due - self._due, self.IDLE) * self.FPS)):
                    self._p.stdin.write(self._last)
                    self.frames += 1
            self._last, self._due = jpeg, due

    def close(self) -> bool:
        with self._lock:
            p, self._p = self._p, None
            if self._last is not None:
                p.stdin.write(self._last * self.FPS)            # hold the last picture for a second
                self.frames += self.FPS
            p.stdin.close()
            return p.wait(timeout=120) == 0 and self.frames > 0
