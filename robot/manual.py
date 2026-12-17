"""Steering the robot by hand: driving and the arm at the same time, from the headset or the keyboard.

Every call moves it for at most a tenth of a second, so nothing runs on when nobody is steering any more. Within the
servos' and the wheels' limits, with real contacts: the arm gives way when it meets something, and the body stops.
"""

from __future__ import annotations

import math
import time

import numpy as np

from robot import arm

READY = np.array([1.26, -1.05, 1.5, -.45, math.pi / 2, 0.])       # in front of the robot, the hand pointing down
PRESETS = {"ready": READY, "fold": arm.STOWED}
DRIVE, TURN, TILT = 0.45, 75.0, 45.0                  # m/s, degrees/s: folded
DRIVE_OUT, TURN_OUT = 0.22, 35.0                      # with the arm stretched out, or something in the hand
GAIN = 4.0                                            # 1/s: how fast the wheels get up to speed, and stop
LAG = np.array([.03, .14, .18, .21, .2, .2])          # joints pushed this far off their goal: something is in the way


def parse(raw):
    """The arm's part of a request, checked. "hand": the pose of somebody's own hand (place, quaternion, and which way
    they faced, as WebXR has them); "nudge": how fast to move and turn the hand, each -1..1, in the robot's own
    directions (right, forward, up; left round, down, about itself)."""
    def numbers(values, count, limit):
        if not isinstance(values, list) or len(values) != count or not all(
                type(n) in (float, int) and -limit <= n <= limit for n in values):
            raise ValueError("bad arm input")
        return np.array(values, float)

    if not isinstance(raw, dict) or raw.get("mode") not in ("hand", "nudge"):
        raise ValueError("bad way of steering the arm")
    epoch, preset = raw.get("epoch", 0), raw.get("preset")
    if type(epoch) is not int or not 0 <= epoch < 2 ** 31 or preset not in (None, "ready", "fold"):
        raise ValueError("bad arm action")
    out = dict(mode=raw["mode"], epoch=epoch, preset=preset, jaw=numbers([raw.get("jaw", 0)], 1, 1)[0],
               slow=raw.get("slow") is True)
    if out["mode"] == "hand":
        out["pose"] = numbers(raw.get("pose"), 8, 100)
        if not .999 <= np.linalg.norm(out["pose"][3:7]) <= 1.001 or abs(out["pose"][7]) > math.pi + .001:
            raise ValueError("bad hand pose")
    else:
        out["move"] = numbers(raw.get("move", [0] * 6), 6, 1)
    return out


def nudge(q, shift, spin) -> np.ndarray:
    """Change of the joints that moves the grip by `shift` (m) and turns the hand by `spin` (rotation vector), both in
    the robot's frame. Damped, for a straight elbow or a hand pointing straight down."""
    f = arm.forward(q)
    up, yaw = np.array([0., 0., 1.]), q[1] + q[2] + q[3]
    axes = np.array([up, up, up, [-math.cos(yaw), -math.sin(yaw), 0.], f["out"]])
    pivots = np.array([f[k] for k in ("shoulder", "elbow", "wrist", "pivot", "pivot")])
    J = np.zeros((6, 6))
    J[:3, 0] = up
    J[:3, 1:] = np.cross(axes, f["grip"] - pivots).T
    J[3:, 1:] = .13 * axes.T
    return np.linalg.solve(J.T @ J + .0004 * np.eye(6), J.T @ np.r_[shift, .26 * np.asarray(spin)])


def between(a, b):
    """(shift, half the rotation vector) from one pose of somebody's hand to the next; None if tracking jumped."""
    v, w, u, t = a[3:6], a[6], b[3:6], b[6]
    axis = w * u - t * v + np.cross(v, u)
    if w * t + u @ v < 0:
        axis = -axis
    shift = b[:3] - a[:3]
    return None if np.linalg.norm(shift) > .18 or np.linalg.norm(axis) > .35 else (shift, axis)


class Manual:
    def __init__(self, c) -> None:
        self.c = c
        self.key = self.previous = self.basis = None
        self.speed = np.zeros(2)                      # forward (m/s), turning (deg/s), as they are now
        self.last = -9.0                              # when it last moved
        self.rest = self.gone = 0.0
        self.stopped = False                          # by something in the way
        self.status = "ready"

    def folded(self) -> bool:
        return max(np.abs(self.c.real_arm()["q"] - arm.STOWED).max(), np.abs(self.c._arm_goal["q"] - arm.STOWED).max()) < .045

    def step(self, dt, drive=0.0, turn=0.0, tilt=0.0, command=None, basis=None) -> bool:
        """Move for `dt` seconds: the body (-1..1 each), and the arm by `command` (see parse). `basis`: turns directions
        of somebody's room into the robot's; without it, their forward is the robot's. True if anything moved."""
        c, now = self.c, time.monotonic()
        dt = min(dt, .1)
        if command is None:
            self.key = None
        elif self._engaged(command, basis):
            return False
        if command is not None or drive or turn or tilt or np.abs(self.speed).max() > .005:
            self.last = now
        if dt <= 0 or now - self.last > 2.0:          # (what was let go of may still fall or roll)
            self.speed[:] = 0
            return False
        tick = c.m.opt.timestep
        self.rest += dt
        n = int(self.rest / tick)
        if not n:
            return False
        self.rest -= n * tick
        dt = n * tick
        self.status = "ready"
        goal = c._arm_goal
        start, end = goal["q"], self._arm(command, dt, basis) if command is not None else goal["q"]
        if tilt:
            c.horizon = min(60.0, max(-30.0, c.horizon + tilt * TILT * dt))
        fast, round_ = (DRIVE, TURN) if self.folded() else (DRIVE_OUT, TURN_OUT)
        want = np.array([drive * fast, turn * round_])
        for k in range(n):
            self.speed += (want - self.speed) * min(1.0, GAIN * tick * 2)
            self._roll(tick)
            goal["q"] = start + (end - start) * ((k + 1) / n)
            c._command_arm()
            c._mj.mj_step(c.m, c.d)
        goal["q"] = end
        c._sync_objects()
        return True

    def _engaged(self, command, basis) -> bool:
        """The first moment of holding on only says where the hand starts from."""
        key = command["mode"], command["epoch"], command["preset"]
        if key == self.key:
            return False
        self.key, self.previous = key, command.get("pose")
        if self.previous is not None:
            s, k = math.sin(self.previous[7]), math.cos(self.previous[7])
            self.basis = np.array([[k, 0, -s], [-s, 0, -k], [0, 1, 0]])
        return self.previous is not None

    def _arm(self, command, dt, basis) -> np.ndarray:
        """Where the joints should be at the end of this step."""
        c, q = self.c, self.c._arm_goal["q"]
        most = .7 * arm.SPEED * dt
        share = .25 if command["slow"] else 1.0
        if command["preset"]:
            off = PRESETS[command["preset"]] - q
            change = off / max(1.0, np.max(np.abs(off) / most))
            self.status = ("there: " if np.abs(off).max() < .005 else "going to: ") + command["preset"]
        elif command["mode"] == "hand":
            moved = between(self.previous, command["pose"])
            self.previous = command["pose"]
            if moved is None:
                self.key = None
                return q
            turn = self.basis if basis is None else basis
            change = share * nudge(q, turn @ moved[0], turn @ moved[1])
        else:
            f = arm.forward(q)
            right = np.cross(f["out"], f["above"])
            spin = command["move"][3] * np.array([0, 0, 1.0]) - command["move"][4] * right + command["move"][5] * f["out"]
            change = share * nudge(q, command["move"][:3] * .22 * dt, spin * .6 * dt)
        if not command["preset"] and command["jaw"]:
            c._arm_goal["open"] = float(np.clip(c._arm_goal["open"] + command["jaw"] * .12 * share * dt, 0, arm.OPENING))
        wanted = q + np.clip(change, -most, most)
        end = np.clip(wanted, arm.LOW, arm.HIGH)
        if np.abs(end - wanted).max() > 1e-9:
            self.status = "as far as the arm goes"
        # Not further into what it already pushes against, nor into the robot itself.
        real = c.real_arm()["q"]
        lag = np.abs(end - real)
        if np.any((lag > LAG) & (lag > np.abs(q - real))) or arm.self_clearance(end) < .003:
            self.status = "something is in the way"
            return q
        return end

    def _roll(self, tick) -> None:
        """One small step of the wheels; not into anything, and not on when the arm is pushed back."""
        c, (v, w) = self.c, self.speed
        if abs(v) < 1e-4 and abs(w) < 1e-2:
            return
        if (np.abs(c._arm_goal["q"] - c.real_arm()["q"]) > 1.6 * LAG).any():
            self.speed[:] = 0
            self.status = "the arm is against something"
            return
        c.yaw = (c.yaw + w * tick) % 360
        if abs(v) >= 1e-4:
            a = math.radians(c.yaw)
            x, z = c.x + v * tick * math.sin(a), c.z + v * tick * math.cos(a)
            # Room for the body: looked up every few millimetres, a little ahead, and always before it moves on after
            # having been stopped (so it never creeps into a counter bit by bit).
            if self.gone + abs(v) * tick > 0.004 or self.stopped:
                ahead = math.copysign(0.012, v)
                if not c._clear(x + ahead * math.sin(a), z + ahead * math.cos(a)):
                    self.speed[0], self.stopped = 0.0, True
                    self.status = "something is in the way"
                    c._place_base()
                    return
                self.gone, self.stopped = 0.0, False
            self.gone += abs(v) * tick
            c.x, c.z = x, z
        c._place_base()

    def readings(self) -> dict:
        c = self.c
        real = c.real_arm()
        fingers, touching = {c.m.geom(side).id for side in ("left", "right")}, set()
        for contact in c.d.contact:
            pair = {int(g) for g in contact.geom}
            if len(pair & fingers) == 1:
                touching |= pair & fingers
        return dict(joints=[float(real["q"][0]), *np.degrees(real["q"][1:]).tolist()], gap=round(float(real["open"]) * 1000),
                    contacts=len(touching), folded=bool(self.folded()), status=self.status)
