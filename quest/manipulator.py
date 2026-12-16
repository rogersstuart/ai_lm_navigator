"""Moving the robot's arm and fingers by hand, within its speed limits."""
import math
import time

import numpy as np

from robot import arm

READY = np.array([1.26, -1.05, 1.5, -.45, math.pi / 2, 0.])
PRESETS = {"ready": READY, "fold": arm.STOWED}


def parse(raw):
    def numbers(values, count, limit):
        if not isinstance(values, list) or len(values) != count or not all(
                type(n) in (float, int) and -limit <= n <= limit for n in values):
            raise ValueError("Invalid arm input")
        return np.array(values, float)

    if not isinstance(raw, dict) or raw.get("mode") not in ("hand", "joints"):
        raise ValueError("Invalid arm mode")
    epoch = raw.get("epoch")
    preset = raw.get("preset")
    if type(epoch) is not int or not 0 <= epoch <= 2**31-1 or preset not in (None, "ready", "fold"):
        raise ValueError("Invalid arm action")
    command = dict(mode=raw["mode"], epoch=epoch, preset=preset,
                   jaw=numbers([raw.get("jaw", 0)], 1, 1)[0], slow=raw.get("slow") is True)
    if command["mode"] == "hand":
        pose = numbers(raw.get("pose"), 8, 100)
        if not .999 <= np.linalg.norm(pose[3:7]) <= 1.001 or abs(pose[7]) > math.pi+.001:
            raise ValueError("Invalid grip pose")
        command["pose"] = pose
    else:
        command["axes"] = numbers(raw.get("axes"), 6, 1)
    return command


def hand_delta(q, a, b, basis):
    # Smallest rotation between two measured controller orientations, in robot axes.
    v, w, u, t = a[3:6], a[6], b[3:6], b[6]
    axis = w*u - t*v + np.cross(v, u)
    if w*t + u@v < 0:
        axis = -axis
    position = b[:3]-a[:3]
    if np.linalg.norm(position) > .18 or np.linalg.norm(axis) > .35:
        return None  # tracking origin jumped
    # Differential IK at the grip centre. Damping handles a vertical wrist or straight elbow.
    f = arm.forward(q)
    up = np.array([0., 0., 1.])
    yaw = sum(q[1:4])
    axes = np.array([up, up, up, [-math.cos(yaw), -math.sin(yaw), 0.], f["out"]])
    pivot = np.array([f[k] for k in ("shoulder", "elbow", "wrist", "pivot", "pivot")])
    jac = np.zeros((6, 6))
    jac[:3, 0] = up
    jac[:3, 1:] = np.cross(axes, f["grip"]-pivot).T
    jac[3:, 1:] = .13 * axes.T
    target = np.r_[basis @ position, .26 * (basis @ axis)]
    return np.linalg.solve(jac.T @ jac + .0004*np.eye(6), jac.T @ target)


class Manipulator:
    def __init__(self, robot):
        self.c = robot
        self.key = None
        self.last = -9.                               # when it was last told to move
        self.status = "Hold right grip"
        self.remainder = 0.

    def folded(self):
        return (np.max(np.abs(self.c.real_arm()["q"]-arm.STOWED)) < .045 and
                np.max(np.abs(self.c._arm_goal["q"]-arm.STOWED)) < .045)

    def step(self, command, dt):
        c = self.c
        goal = c._arm_goal
        q = goal["q"]
        self.status = "Hold right grip"
        if command is None:
            self.key = None
        else:
            key = (command["mode"], command["epoch"], command["preset"])
            if key != self.key:
                self.key = key
                self.previous = command.get("pose")
                if self.previous is not None:
                    # Freeze heading on clutch-down, so looking around cannot move the tool.
                    a = self.previous[7]
                    s, co = math.sin(a), math.cos(a)
                    self.basis = np.array([[co, 0, -s], [-s, 0, -co], [0, 1, 0]])
                self.status = "Engaged"
                return False
            self.last = time.monotonic()
        if dt <= 0 or time.monotonic() - self.last > 2.:      # (what was let go of may still fall or roll)
            return False
        tick = c.m.opt.timestep
        self.remainder += min(dt, .1)
        n = int(self.remainder/tick)
        if not n:
            return False
        dt = n*tick
        self.remainder -= dt
        if command is not None:
            preset = command["preset"]
            speed = .7 * arm.SPEED * dt
            factor = .25 if command["slow"] else 1.
            self.status = "Precision" if factor < 1 else "Engaged"
            if preset:
                diff = PRESETS[preset]-q
                delta = diff / max(1., np.max(np.abs(diff)/speed))
                self.status = ("At " if np.max(np.abs(diff)) < .005 else "To ") + preset
            elif command["mode"] == "hand":
                delta = hand_delta(q, self.previous, command["pose"], self.basis)
                self.previous = command["pose"]
                if delta is None:
                    self.key = None
                    self.status = "Recentered"
                    return False
                delta *= factor
            else:
                delta = speed * command["axes"]
            if not preset:
                goal["open"] = float(np.clip(goal["open"] + command["jaw"]*.12*factor*dt, 0, arm.OPENING))
            candidate = q + np.clip(delta, -speed, speed)
            bounded = np.clip(candidate, arm.LOW, arm.HIGH)
            if not np.array_equal(bounded, candidate):
                self.status = "Joint limit"
            # Do not accumulate a motion target through a contact or the robot's body.
            actual = c.real_arm()["q"]
            lag = np.abs(bounded-actual)
            if np.any((lag > [.03, .14, .18, .21, .2, .2]) & (lag > np.abs(q-actual))) or arm.self_clearance(bounded) < .003:
                self.status = "Blocked"
            else:
                goal["q"] = bounded
        c._place_base()
        # Follow the same servo targets as move_arm, without taking a redundant head photo.
        target = goal["q"]
        for k in range(n):
            goal["q"] = q + (target-q)*((k+1)/n)
            c._command_arm()
            c._mj.mj_step(c.m, c.d)
        goal["q"] = target
        c._sync_objects()
        return True

    def readings(self):
        c = self.c
        state = c.real_arm()
        fingers = {c.m.geom(side).id for side in ("left", "right")}
        touching = set()
        for contact in c.d.contact:
            pair = set(contact.geom)
            if len(pair & fingers) == 1:
                touching.update(pair & fingers)
        return dict(joints=[float(state["q"][0]), *np.degrees(state["q"][1:]).tolist()],
                    gap=round(float(state["open"])*1000), contacts=len(touching),
                    folded=bool(self.folded()), status=self.status)
