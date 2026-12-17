"""The grabbing subsystem: "pick up what is in THIS box". One box in one picture comes in; everything else
is decided here with standard robotics methods. No language model in the loop: the one thing only GPT can do,
say whether what is now in the hand is the right thing, comes back as a single question at the end (`check`).

    measure   exact place of the thing: the box gives the line of sight, pictures from several known
              positions of the gripper camera give the distance along it          robot/track.py
    observe   a 3D map of what stands around it: the arm moves its camera sideways, two pictures give
              true distances (stereo), the depth model fills in plain surfaces    robot/stereo.py, space.py
    choose    every spot on the floor x every way to hold it: which are possible?  robot/stand.py
              Go to the best. If it turns out not to work, the next best is already known.
    look down from above the thing: its exact outline, which way it lies, how wide it is
    move      a collision-free path for the arm (OMPL, RRT-Connect), the last bit in a straight line;
              the arm feels if it is stopped                                       robot/motion.py

    aim       just before closing in, a close-up from the hand camera: where in it is the target? If that is not
              where the hand aims, correct the aim and look again (`look_close`).
    check     lift it in front of the cameras on the head: is it the right thing? If not, put it back.

It reports failure honestly: could not measure it, no side is possible, or closed on nothing.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from robot import arm, motion, stereo
from robot.perception import localize_box
from robot.space import Space
from robot.stand import BODY, MARGIN, Thing, grasps, room, search, to_map, to_robot, ways
from robot.track import Shot, Target

# How careful to be, strictest first: (is what's hidden behind things occupied?, room the arm insists on, how much of
# it may be in space nobody has seen, room the body insists on, only where the floor map knows a way?). What is
# proven safe comes first; if nothing is, a little risk is better than giving up -- the arm stops at a touch, the
# body at its bumper.
CARE = ((True, MARGIN, 0.35, 0.008, True), (False, MARGIN, 0.35, 0.008, True), (False, MARGIN, 1.0, 0.008, True),
        (False, MARGIN, 1.0, -0.02, True), (False, -0.012, 1.0, -0.02, True), (False, MARGIN, 1.0, -0.02, False))
FROM_AFAR = ((False, -0.04, 0.85, 0.0, True), (False, -0.04, 1.0, -0.03, False))
REACH_ENOUGH = 0.045                                  # metres short of the grip where closing the hand already holds it
FRONT = 0.36                                          # the hand this far ahead for taking pictures


def on_line(eye, ray, p) -> np.ndarray:
    """The point on the line of sight `ray` from `eye` that fits an earlier estimate `p` best: at the same height if
    the camera looks down on it, else the nearest one."""
    if ray[2] < -0.35:
        d = (p[2] - eye[2]) / ray[2]
        if d > 0.03:
            return eye + d * ray
    return eye + max(float((p - eye) @ ray), 0.03) * ray


class Grabber:
    # Use the target to take drift out of the robot's own position? Tried: 35 of 45 grabs with it, 40 without. Encoders
    # and a gyro drift only ~1 cm on the way to a table, less than one such sighting is off.
    LANDMARK = False
    TRUST_HEAD = 1.6                                  # metres: measured by the head from nearer, a big thing needs no more
    ARM_FROM = 1.05                                   # metres: farther away than it can reach, the arm stays folded
    TRIES = 8                                         # standing places
    # Tilt the head at the target (pointed at, and to measure it). Measured 2026-12-16: a mug on the floor 0.9 m ahead is
    # found at once instead of never; exam grabs (27, --real) 26 with it, 25 level, with less turning.
    LOOK_AT = True

    def __init__(self, c, sensor, follower, recorder, dbg=None, log=print) -> None:
        self.c, self.sensor, self.follower, self.recorder = c, sensor, follower, recorder
        self.dbg = dbg if dbg is not None else {}
        self.log = log
        self.target: Target | None = None
        self.thing: Thing | None = None
        self.space: Space | None = None
        self.views: list = []                         # (depth, pos, fwd, up, own arm, trust or None)
        self.outline = None                           # (angle, length, width) seen from above
        self.tried: list = []                         # places that did not work
        self.bumps = np.zeros((0, 3))                 # where the arm ran into something unseen
        self.been: list = []                          # where the robot has stood
        self.touched = False                          # the hand ran into something while closing in
        self.by_head = math.inf                       # from how near the cameras on the head measured it
        self.in_vain = 0                              # how often measuring on the way failed in a row
        self.passing: list = []                       # pictures of the target taken while walking
        self.seen_from: list = []                     # see step_back
        self.looked: list = []                        # where it has looked for a way round from
        self.check = None                             # pictures of what the hand holds -> is it the target?
        self.look_close = None                        # (close-up, its window, `chosen`) -> box of the target in it, or None
        self.find_lost = None                         # the same question after it was knocked: -> its box, or None
        self.chosen = None                            # the picture the target was chosen in, its box drawn
        self.vague = 0                                # how often it was not sure enough of the place to grab
        self.reaimed = 0                              # how often a close look has corrected the aim
        self.cut = False                              # the box it was corrected by was cut off by the picture's edge
        self.confirmed = None                         # where the target was when a close look last confirmed it
        self.lifted = None                            # (way up, way in) of the last grab
        self.not_it: list = []                        # where something else was picked up by mistake

    # --- filming --------------------------------------------------------------------
    def _film(self) -> None:
        if self.recorder.debug_compose is None:
            return
        from PIL import Image, ImageDraw
        hand, main = (Image.fromarray(p).resize((320, 320)) for p in (self.c.hand_image(), self.c.last_event.frame))
        out = Image.fromarray(self.c.outside_image()).resize((640, 640)).crop((0, 130, 640, 450))
        im = Image.new("RGB", (640, 704), (15, 15, 15))
        im.paste(main, (0, 0))
        im.paste(hand, (320, 0))
        im.paste(out, (0, 320))
        d = ImageDraw.Draw(im)
        for xy, t in (((4, 4), "robot's fixed camera"), ((324, 4), "gripper camera"),
                      ((4, 324), "outside view (video only)"), ((6, 650), str(self.dbg.get("status", ""))[:100])):
            d.text(xy, t, fill=(0, 255, 0))
        self.recorder.frames.append(np.asarray(im))

    # --- where things are ----------------------------------------------------------------
    def _at(self):
        """(x, y, yaw) of the robot, by its own estimate."""
        return tuple(float(v) for v in self.sensor.pose_now())

    def _hand_axes(self):
        at = self._at()
        pos, fwd, up = self.c.hand_camera()
        return to_map(pos, at), to_map(fwd, at, False), to_map(up, at, False)

    def _head_axes(self):
        at, p = self._at(), math.radians(self.sensor.tilt())
        return (to_map(np.array([0, 0, self.sensor.cam_height]), at), to_map(np.array([0, math.cos(p), -math.sin(p)]), at, False),
                to_map(np.array([0, math.sin(p), math.cos(p)]), at, False))

    def _away(self) -> float:
        return math.dist(self._at()[:2], self.target.p[:2])

    def _turn_to(self, point, tolerance=0.5) -> None:
        x, y, yaw = self._at()
        turn = (math.degrees(math.atan2(point[0] - x, point[1] - y)) - yaw + 180) % 360 - 180
        self._turn(turn, tolerance)

    SWEEP = 0.035                                     # metres the arm must stay from everything when the body carries it
    SWEEP_MOST = 70.0                                 # degrees: for more than this it is folded anyway

    def _arm_may_stay_out(self, turn=0.0, ahead=0.0) -> bool:
        """The body is about to turn (degrees) or drive (metres) a little. Does the arm stay clear of everything on the
        way as it is, or lifted a bit? (Folding it and stretching it out again takes several seconds.) If so, it is
        ready for that now. Only where the 3D map is good, and through nothing it has not looked at."""
        if self.space is None or self.thing is None or not any(v[5] is not None for v in self.views) \
                or self._away() > 1.1 or abs(turn) > self.SWEEP_MOST or self.lifted is not None:
            return False
        now, (x, y, yaw) = self.c.arm(), self._at()
        if np.abs(now["q"] - arm.STOWED).max() < 0.05:
            return True
        a = math.radians(yaw)
        steps = np.linspace(0, 1, max(2, int(max(abs(turn) / 3, abs(ahead) / 0.02)) + 1))
        ats = [(x + ahead * u * math.sin(a), y + ahead * u * math.cos(a), yaw + turn * u) for u in steps]
        self.space.guard = self._body_of_it(1.0)
        try:
            for up in (0.0, 0.08, 0.16):
                q = now["q"].copy()
                q[0] = min(q[0] + up, arm.HIGH[0])
                lift = np.linspace(now["q"], q, 6)
                balls = arm.balls(q, now["open"])[0]
                if min(float(room(self.space, q, at, now["open"])) for at in ats) < self.SWEEP or \
                        max(float(self.space.unseen(to_map(balls, at)).mean()) for at in ats) > 0.1 or \
                        float(room(self.space, lift, ats[0], now["open"]).min()) < 0.5 * self.SWEEP:
                    continue
                if up:
                    path, times = motion.timed(np.array([now["q"], q]))
                    if self._run(path, times, "lifting the arm clear to turn", seconds=0.1, give=0.6)["stopped"] is not None:
                        return False
                return True
            return False
        finally:
            self.space.guard = None

    def _turn(self, turn, tolerance=0.5) -> None:
        if abs(turn) > tolerance:
            if not self._arm_may_stay_out(turn=turn):
                self._stow()                          # never sweep the counter with it
            self.recorder.step(self.c, "RotateRight" if turn > 0 else "RotateLeft", degrees=abs(turn))

    # --- moving the arm ----------------------------------------------------------------------
    def _run(self, path, times, status=None, **kw):
        if status:
            self.dbg["status"] = status
        return self.c.move_arm(path, times, film=self._film if self.recorder.debug_compose else None, **kw)

    def _here(self) -> Space:
        """The map the arm plans in: around the target if that is near, else of what is in front of us."""
        if self.space is not None and self._away() < 1.25:
            return self.space
        x, y, yaw = self._at()
        ahead = to_map(np.array([0, 0.45, 0]), (x, y, yaw))
        space, f = Space(ahead), self.sensor.read()
        pos, fwd, up = self._head_axes()
        space.add(f.depth, pos, fwd, up, mask=self._own_arm(pos, fwd, up, f.depth.shape))
        # What the hand has seen from about here is far more exact; and where it was stopped, something is.
        for depth, vpos, vfwd, vup, own, trust in self.views[-6:]:
            if trust is not None and math.dist(vpos[:2], (x, y)) < 1.0:
                space.add(depth, vpos, vfwd, vup, mask=own, trust=trust)
        space.add_floor_map(self.follower.grid, 0.97)
        space.add_bumps(self.bumps)
        return space

    def _arm_to(self, q, gap=0.0, status=None, space=None) -> bool:
        """Move to joints `q` by a collision-free path. False if there is none or it was stopped."""
        now = self.c.arm()
        space, at, wide = space or self._here(), self._at(), max(gap, now["open"])
        # For the hand closing in, the target is no obstacle (Space.around). On the way there it is: the arm used to
        # sweep light things over without feeling it. If there is no way past it, then at least past its core.
        way = None
        for part in (1.0, 0.5, 0.0):
            space.guard = self._body_of_it(part)
            way = motion.path(space, now["q"], q, at, gap=wide)
            if way is not None or space.guard is None:
                break
        space.guard = None
        if way is None:
            self.log(f"  no path for the arm (room where it is {room(space, now['q'], at, wide) * 100:.0f} cm, "
                     f"where it should go {room(space, q, at, wide) * 100:.0f} cm)")
            return False
        path, times = motion.timed(way)
        if self._run(path, times, status, open=gap, seconds=0.25, give=0.6)["stopped"] is None:
            return True
        self.log("  the arm touched something on the way; going back")
        self._remember_bump(path)
        self._retreat(path)
        return False

    def _body_of_it(self, part):
        """The target as an obstacle for the arm: a cylinder around it, `part` of its radius (None: no obstacle)."""
        t = self.thing
        if t is None or not part or self.lifted is not None:
            return None
        return (*t.p[:2], part * max(t.width, t.length or 0) / 2, t.table, t.p[2] + t.height / 2)

    def _remember_bump(self, path) -> None:
        """Something is just ahead of where the arm was stopped. Mark that in the map, so that the next path
        goes another way."""
        q = self.c.arm()["q"]
        k = int(np.argmin(np.abs(path - q).max(1)))
        at, (here, r), (there, _) = self._at(), arm.balls(q, 0.0), arm.balls(path[min(k + 6, len(path) - 1)], 0.0)
        step = there - here
        far = np.linalg.norm(step, axis=1)
        m = far > 0.01
        ahead = to_map(here[m] + step[m] / far[m, None] * (r[m, None] + 0.025), at)
        space = self._here()
        unseen = ahead[space.distance(ahead) > 0.02]  # (what the map knows already needs no mark)
        self.bumps = np.vstack([self.bumps, unseen])
        space.add_bumps(unseen)

    def _retreat(self, path) -> None:
        """Back along the way it came: that was free a moment ago."""
        q = self.c.arm()["q"]
        k = int(np.argmin(np.abs(path - q).max(1)))
        back, times = motion.timed(np.vstack([q, path[:k + 1][::-1]]), 0.6)
        self._run(back, times, seconds=0.2)

    def _stow(self) -> None:
        if np.abs(self.c.arm()["q"] - arm.STOWED).max() > 0.05 and not self._arm_to(arm.STOWED, status="folding the arm"):
            # No free way on the map (it is not perfect): up first, then fold, feeling the way.
            q = self.c.arm()["q"]
            up = q.copy()
            up[0] = arm.HIGH[0]
            path, times = motion.timed(np.array([q, up, np.r_[up[0], arm.STOWED[1:]], arm.STOWED]), 0.7)
            self._run(path, times, seconds=0.2, open=0.0)

    # --- pictures --------------------------------------------------------------------------------
    def _own_arm(self, pos, fwd, up, shape):
        """Pixels of a picture in which the robot sees its own arm (known from the joints)."""
        now = self.c.arm()
        c, r = arm.balls(now["q"], now["open"])
        R = np.stack([np.cross(fwd, up), -np.asarray(up), fwd])
        q = (to_map(c, self._at()) - pos) @ R.T
        mask = np.zeros(shape, np.uint8)
        f = shape[1] / 2
        for (x, y, z), radius in zip(q, r):
            if z > 0.03:
                cv2.circle(mask, (int(f * x / z + f), int(f * y / z + shape[0] / 2)), int(f * (radius + .012) / z) + 2, 1, -1)
        return mask.astype(bool)

    def _shot(self, near: float, far: float) -> Shot:
        """Gripper-camera picture, zoomed in as far as possible while the target stays in it wherever it is
        between `near` and `far` on its line of sight."""
        pos, fwd, up = self._hand_axes()
        right, seen = np.cross(fwd, up), []
        size = max(*self.target.box[2:] - self.target.box[:2]) / self.target.ref.f
        for d in np.linspace(near, far, 5):
            v = self.target.at(d) - pos
            z = v @ fwd
            if z > 0.1:
                x, y, r = 0.5 + v @ right / z / 2, 0.5 - v @ up / z / 2, 0.8 * size * d / z / 2
                seen += [(x - r, y - r), (x + r, y + r)]
        win = (0.0, 0.0, 1.0, 1.0)
        if seen:
            lo, hi = np.clip(np.min(seen, 0), 0, 1), np.clip(np.max(seen, 0), 0, 1)
            half = float(np.clip((hi - lo).max() / 2, 0.08, 0.5))
            x, y = np.clip((lo + hi) / 2, half, 1 - half)
            win = (x - half, y - half, x + half, y + half)
        return Shot.make(self._hand_picture(win), pos, fwd, up, win)

    def _hand_picture(self, win=(0.0, 0.0, 1.0, 1.0)):
        pic = self.c.hand_image(win)
        if self.recorder.show:
            self.recorder.show(hand=pic)
        return pic

    # --- 1. measure: exactly where is it? ------------------------------------------------------------
    def lock(self, box) -> bool:
        """`box` = [x0, y0, x1, y1] (0..1) in the fixed camera's CURRENT picture."""
        x0, y0, x1, y1 = box
        half = float(np.clip(1.6 * max(x1 - x0, y1 - y0), 0.06, 0.5))
        cx, cy = (float(np.clip(v, half, 1 - half)) for v in ((x0 + x1) / 2, (y0 + y1) / 2))
        win = (cx - half, cy - half, cx + half, cy + half)
        pic = self.c.zoom_image(win)
        self.chosen = chosen_picture(self.c, box) if self.look_close or self.find_lost else None
        n = pic.shape[0] / (2 * half)
        ref = Shot.make(pic, *self._head_axes(), win)
        t = self.target = Target(ref, [(x0 - win[0]) * n, (y0 - win[1]) * n, (x1 - win[0]) * n, (y1 - win[1]) * n])
        det = localize_box(box, "target", self.sensor.read())         # roughly how far, to point the camera
        self._take_head_view()                        # (before the arm gets into the picture)
        flat = math.hypot(t.line[0], t.line[1])
        guess = float(np.clip(det.distance / flat, 0.6, 5.0)) if det is not None else None
        if guess is not None and guess * flat > self.ARM_FROM:
            # Too far to reach it anyway: the depth model's rough distance will do to set out. On the way the fixed
            # camera measures it (_measure_walking); unfolding the arm for that would only cost time.
            t.p, t.slack, t.unsure = t.at(guess), 0.35 * guess, True
            if self._measure_walking(0.5 * guess, 2.0 * guess):
                t.slack = 0.03 + 0.05 * t.distance
            else:
                self.log(f"  about {guess * flat:.1f} m away: walking nearer before measuring it")
            self._know()
            return True
        for near, far in ([(0.55 * guess, 1.8 * guess)] if guess else []) + [(0.6, 5.0)]:
            if self._measure(near, far):
                t.slack = 0.03 + 0.05 * t.distance
                break
        else:
            if guess is None:
                return False
            t.p, t.slack, t.unsure = t.at(guess), 0.35 * guess, True
            self.log(f"  using the depth model's rough distance for now: {guess * flat:.1f} m")
        self._know()
        return True

    def _stations(self, distance: float, space) -> list:
        """Joint poses from which to photograph the target, the hand in front of the robot. The first two look
        the same way, one to the right of the other: a stereo pair. The others are higher and lower."""
        t, at = self.target, self._at()
        aim = to_robot(t.at(distance), at)
        flat = math.hypot(t.line[0], t.line[1])
        level = float(aim[2]) + max(math.hypot(aim[0], aim[1]) - FRONT, 0.1) * -t.line[2] / flat
        out = []
        for high in (float(np.clip(level + 0.10, 0.80, 1.28)), 1.05, 1.20):       # (if there is a shelf in the way)
            for ahead in (FRONT, 0.24):
                out = []
                middle = aim - np.array([0.0, ahead, high - 0.06])
                for k, (x, z) in enumerate(((-0.09, high - 0.06), (0.09, high - 0.06), (0.0, high + 0.08),
                                            (0.0, high - 0.22), (0.0, high - 0.34))):
                    grip = np.array([x, ahead, max(z, min(float(aim[2]) + 0.06, 1.15), 0.62)])
                    look = middle if k < 2 else aim - grip
                    look = look / np.linalg.norm(look)
                    s = arm.inverse(grip, look, np.array([look[1], -look[0], 0.0]) / math.hypot(look[0], look[1]))[0]
                    s = s[~np.isnan(s[:, 0])]
                    s = s[arm.self_clearance(s) > 0.01] if len(s) else s
                    s = s[room(space, s, at, 0.0) > 0.005] if len(s) else s      # (don't even try to go into something)
                    if len(s):
                        last = out[-1] if out else self.c.arm()["q"]
                        out.append(s[np.argmin(np.abs(s - last).max(1))])
                    elif k < 2:
                        break
                else:
                    return out
        return out

    def _measure(self, near: float, far: float, pushed: float = 0.0) -> bool:
        """Photograph the target from several places and work out its distance, which is somewhere in
        `near`..`far` along the line of sight. `pushed`: it may have moved aside by so much. The first two
        pictures also show, in stereo, what is around it."""
        if not pushed and self.target.p is not None and self._away() > self.ARM_FROM - 0.2 * self.target.unsure:
            if self._measure_walking(near, far):
                self.in_vain = 0
                return True
            self.in_vain += 1
            if self.in_vain < 2:
                return False
            self.in_vain = 0                          # twice now: better to stop and use the arm than to wander about
        t, shots, pair, echoes = self.target, [], [], []
        before = t.p, t.ref, t.evidence, t.unsure
        known = t.p is not None and not t.unsure
        here = self._here()
        for k, q in enumerate(self._stations(t.distance if t.p is not None else (near + far) / 2, here)):
            if self._arm_to(q, 0.0, "measuring: pictures from several places", here):
                shots.append(self._shot(near, far))
                echoes += self._echo()
                if k < 2:
                    pair.append((self._hand_picture(), *self._hand_axes()))
        if not pushed and known and len(shots) >= 3:
            shots, pair, echoes = self._undrift(shots, pair, echoes)
        seen = len(pair) == 2 and self._add_stereo(*pair)
        if len(shots) < 3 and not seen:
            self.log(f"  no room here to photograph it from several places ({len(shots)} worked)")
            return False
        ok = len(shots) >= 3 and (t.recentre(shots, pushed) if pushed else t.measure(shots, near, far))
        if not ok and seen and not pushed:
            d = self._stereo_distance(near, far)      # the second method: what does stereo see there?
            if d is not None and (t.p is None or t.unsure or abs(d - t.distance) < t.slack):
                t.p, t.unsure, ok = t.at(d + 0.25 * float((t.box[2] - t.box[0]) * d / t.ref.f)), False, True
                self.log("  (by stereo)")
        jumped = not known or abs(float((t.p - before[0]) @ t.line)) > 0.05 if ok else False
        if jumped and echoes and t.echo_says(echoes, t.distance) < 0:
            # Now somewhere else than before, and the time-of-flight sensor finds nothing there: a look-alike. (Only
            # then: it looks right through glass, so on its own it is no reason to doubt what the pictures agree on.)
            self.log(f"  nothing is there, says the distance sensor ({t.distance:.2f} m along the line)")
            t.p, t.ref, t.evidence, t.unsure = before
            ok = False
            if not pushed:
                ds = [d for d in np.arange(near, far, 0.02) if t.echo_says(echoes, d) >= 2]
                for lo, hi in self._stretches(ds):    # look again only where it does find something
                    if t.measure(shots, lo - 0.03, hi + 0.03) and t.echo_says(echoes, t.distance) > 0:
                        ok = True
                        break
        if ok:
            w, h = t.size
            self.log(f"  measured: {self._away():.2f} m away, {t.p[2]:.3f} m high, about "
                     f"{w * 100:.0f} x {h * 100:.0f} cm (match {t.quality:.2f})")
        else:
            self.log(f"  could not measure it (match {t.quality:.2f})")
        return ok

    def _undrift(self, shots, pair, echoes):
        """Wheels and gyro drift, the target does not: if it now seems to be somewhere else, it is the robot that is
        not where it thinks. Correct that (robot/estimator.py), and the pictures just taken with it."""
        loc = getattr(self.sensor, "localizer", None)
        if loc is None or not self.LANDMARK:
            return shots, pair, echoes
        t, was = self.target, self._at()
        agree, p = t.find_near(shots, 0.09)
        if agree < t.GOOD + 0.05 or not loc.correct(t.p[:2], p[:2]):
            return shots, pair, echoes
        now = self._at()
        self.log(f"  the target shows that I had drifted {math.dist(was[:2], now[:2]) * 100:.1f} cm, "
                 f"{abs((now[2] - was[2] + 180) % 360 - 180):.1f} degrees")

        def point(v):
            return to_map(to_robot(v, was), now)

        def way(v):
            return to_map(to_robot(v, was, False), now, False)
        return ([replace(s, pos=point(s.pos), R=way(s.R)) for s in shots],
                [(pic, point(pos), way(fwd), way(up)) for pic, pos, fwd, up in pair],
                [(point(pos), way(fwd), way(up), zones, fov) for pos, fwd, up, zones, fov in echoes])

    def _echo(self) -> list:
        """The time-of-flight sensor's reading, as Target.echo_says wants it, without our own fingers in it."""
        zones = self.c.hand_tof() if hasattr(self.c, "hand_tof") else None
        if zones is None:
            return []
        pos, fwd, up = self._hand_axes()
        n, fov = zones.shape[0], self.c.TOF_FOV
        own, half = self._own_arm(pos, fwd, up, (160, 160)), 80 * math.tan(math.radians(fov / 2))
        edge = np.linspace(80 - half, 80 + half, n + 1).astype(int)
        for i in range(n):
            for j in range(n):
                if own[edge[i]:edge[i + 1], edge[j]:edge[j + 1]].any():
                    zones[i, j] = np.nan
        return [(pos, fwd, up, zones, fov)]

    @staticmethod
    def _stretches(ds) -> list:
        """[0.8, 0.82, 1.4] -> [(0.8, 0.82), (1.4, 1.4)]"""
        out = []
        for d in ds:
            if out and d - out[-1][1] < 0.05:
                out[-1] = out[-1][0], d
            else:
                out.append((d, d))
        return out

    def _measure_walking(self, near, far) -> bool:
        """The same without the arm: the pictures the fixed camera took of the target while the robot walked are from
        several places, too."""
        t = self.target
        self._take_head_view()
        # While only the depth model's rough guess is known, the near limit comes from that guess, and it can be far
        # off (once 3.9 m for a mug 1.5 m away). Stereo is the better measurement: from close by, the first surface
        # on the line of sight is what the box looks at.
        start, end = (0.3, max(far, 5.0)) if t.unsure else (near, far)
        d = self._stereo_distance(start, end) if self.views and self.views[-1][5] is not None else None
        if d is not None:                             # both cameras on the head see it
            t.p, t.unsure = t.at(d + 0.25 * float((t.box[2] - t.box[0]) * d / t.ref.f)), False
            self.by_head = self._away()
            self.log(f"  measured with the cameras on the head: {self.by_head:.2f} m away")
            return True
        ok = len(self.passing) >= 3 and t.measure(self.passing[-6:], near, far)
        if ok:
            self.log(f"  measured while walking: {self._away():.2f} m away (match {t.quality:.2f})")
        else:
            self.log(f"  not measured on the way ({len(self.passing)} pictures)")
        return ok

    def _watching(self, walk):
        """Do `walk()`, and take a picture of the target with the fixed camera every few steps, if it is in view."""
        step = self.recorder.step

        def watched(c, action, **kw):
            e = step(c, action, **kw)
            t = self.target
            pos, fwd, up = self._head_axes()
            if action == "MoveAhead" and t.p is not None and all(np.linalg.norm(pos - s.pos) > 0.12 for s in self.passing):
                right, seen = np.cross(fwd, up), []
                for d in (max(t.distance - t.slack, 0.2), t.distance, t.distance + t.slack):
                    v = t.at(d) - pos
                    if v @ fwd < 0.25:
                        return e
                    r = 0.8 * max(t.box[2:] - t.box[:2]) / t.ref.f * d / (v @ fwd) / 2
                    x, y = 0.5 + v @ right / (v @ fwd) / 2, 0.5 - v @ up / (v @ fwd) / 2
                    seen += [(x - r, y - r), (x + r, y + r)]
                lo, hi = np.min(seen, 0), np.max(seen, 0)
                if lo.min() > 0 and hi.max() < 1:
                    half = float(np.clip((hi - lo).max() / 2, 0.06, 0.5))
                    x, y = np.clip((lo + hi) / 2, half, 1 - half)
                    win = (x - half, y - half, x + half, y + half)
                    self.passing.append(Shot.make(self.c.zoom_image(win), pos, fwd, up, win))
            return e
        self.recorder.step = watched
        try:
            return walk()
        finally:
            self.recorder.step = step

    def _stereo_distance(self, near, far) -> float | None:
        """Follow the line of sight through the newest stereo picture until it meets a surface."""
        depth, pos, fwd, up, own, trust = self.views[-1]
        R, f = np.stack([np.cross(fwd, up), -np.asarray(up), fwd]), depth.shape[1] / 2
        for d in np.arange(near, far, 0.01):
            x, y, z = R @ (self.target.at(d) - pos)
            u, v = int(f * x / max(z, .05) + f), int(f * y / max(z, .05) + f)
            if z < 0.15 or not (2 <= u < depth.shape[1] - 2 and 2 <= v < depth.shape[0] - 2) or own[v, u]:
                continue
            here = float(np.median(depth[v - 2:v + 3, u - 2:u + 3]))
            if z >= here:
                # It must be a surface met there, not the edge of something nearer the line slips behind.
                return float(d) if z - here < 0.05 and trust[v, u] > 0.5 else None
        return None

    def _add_stereo(self, left, right) -> bool:
        """Two pictures (rgb, pos, fwd, up) taken side by side -> one depth picture of the surroundings."""
        true = stereo.depth(left[0], right[0], left[1:], right[1:])
        own = self._own_arm(*right[1:], true.shape) | self._own_arm(*left[1:], true.shape)
        true[own] = np.nan                            # (the hand moves along with the camera)
        raw = getattr(self.sensor.depth_source, "raw", None)
        both = stereo.merge(raw(left[0]), true) if raw is not None else None
        if both is None:
            return False
        self.views.append((both[0], *left[1:], own, both[1]))
        return True

    def _know(self) -> None:
        """Put together what is known about the thing from the measurement and the look from above."""
        t = self.target
        down = -float(t.line[2])                      # looking down on it, its top adds to the height seen
        flat = max(math.sqrt(1 - down * down), 0.35)  # (seen from right above its height does not show)
        for _ in range(3):
            w, seen = (float(v) for v in t.size)
            upright, round_ = (seen - w * down) / flat, math.sqrt(max(seen ** 2 - (w * down) ** 2, 0)) / flat
            h = max(0.012, (upright + round_) / 2)    # (a cup is one, a potato the other)
            # Nothing lies under the floor, and where the floor is the robot knows exactly (its camera's height).
            # From 2.5 m the head cameras put a potato on the floor 5 cm too far along the line of sight, half of it
            # under the floor: out of the hand's reach, so "no side" and it gave up without going nearer.
            if t.p[2] - h / 2 >= -0.005 or down < 0.05:
                break
            t.p = t.at(t.distance - (h / 2 - t.p[2]) / down)
        levels = self._table_levels(t.p, w)
        if levels:                                    # better: how far is its middle above the table?
            # All pictures vote, and so does the guess above: in a single one, stereo may smear the rim of the
            # thing over the table next to it (a 15 cm cup once became 3 cm low that way).
            table = max(float(np.median(levels + [t.p[2] - h / 2])), 0.0)          # (the floor is the lowest)
            h = float(np.clip(2 * (t.p[2] - table), 0.012, 1.3 * round_ + 0.01))
        # (From the side a mug's handle makes it look wider than it has to be held. The look from above will
        # tell; until then, don't rule it out.)
        self.thing = Thing(t.p.copy(), min(w, arm.OPENING - 0.015), h)
        if self.outline is not None:
            self.thing.angle, self.thing.length, self.thing.width = self.outline
        self._map()

    def _table_levels(self, p, width) -> list[float]:
        """Height of the surface the thing stands on, measured by stereo all around it, once per picture."""
        levels = []
        for depth, pos, fwd, up, own, trust in self.views:
            if trust is None:
                continue
            h, w = depth.shape
            f = w / 2
            v, u = np.mgrid[0:h:2, 0:w:2]
            z = depth[v, u]
            right = np.cross(fwd, up)
            at = pos + z[..., None] * (fwd + ((u - f) / f)[..., None] * right - ((v - h / 2) / f)[..., None] * up)
            off = np.hypot(at[..., 0] - p[0], at[..., 1] - p[1])
            ok = (off > width / 2 + 0.02) & (off < width / 2 + 0.16) & (trust[v, u] > 0.5) & ~own[v, u] \
                & (at[..., 2] < p[2] - 0.004) & (at[..., 2] > p[2] - 0.25)
            if ok.sum() < 60:
                continue
            count, edge = np.histogram(at[..., 2][ok], bins=np.arange(p[2] - 0.26, p[2] + 0.01, 0.008))
            k = int(np.convolve(count, (1, 1, 1), "same").argmax())
            near = np.abs(at[..., 2] - (edge[k] + 0.004)) < 0.014
            levels.append(float(np.median(at[..., 2][ok & near])))
        return levels

    # --- 2. observe: what stands around it? --------------------------------------------------------------
    def _look_at(self, point) -> None:
        """Tilt the head (its servo) so that `point` is in the middle of its pictures, if it is not already near."""
        if self.LOOK_AT and point is not None:
            self.tilt_towards(self.c, self.sensor, self.recorder, point)

    @staticmethod
    def tilt_towards(c, sensor, recorder, point=None) -> None:
        """Tilt the head at `point` (map coordinates; None: level again, as it rests to drive: tilted, its map gets
        twice the phantom obstacles, floor seen steeply that a small depth error lifts into the obstacle band)."""
        if point is None:
            want = getattr(c, "HEAD_TILT", 0.0)
        else:
            x, y, _ = sensor.pose_now()
            want = math.degrees(math.atan2(sensor.cam_height - point[2], max(math.dist((x, y), point[:2]), 0.1)))
            want = min(60.0, max(-30.0, round(want)))
        now = sensor.tilt()
        if abs(want - now) >= 4 or (point is None and want != now):
            recorder.step(c, "LookDown" if want > now else "LookUp", degrees=abs(want - now))

    def _take_head_view(self) -> None:
        if self.thing is not None:
            self._look_at(self.thing.p)
        raw = getattr(self.sensor.depth_source, "raw", None)
        if raw is not None:
            pos, fwd, up = self._head_axes()
            frame = self.c.last_event.frame
            right = self.c.head_right_image() if getattr(self.c, "HEAD_PAIR", 0) else None
            if right is not None:                     # two cameras on the head: true distances
                aside = self.c.HEAD_PAIR * np.cross(fwd, up)
                both = stereo.merge(raw(frame), stereo.depth(frame, right, (pos, fwd, up), (pos + aside, fwd, up), near=0.45))
                if both is not None:
                    self.views.append((both[0], pos, fwd, up, self._own_arm(pos, fwd, up, frame.shape[:2]), both[1]))
                    return
            self.views.append((raw(frame), pos, fwd, up, self._own_arm(pos, fwd, up, frame.shape[:2]), None))

    def _scale(self, depth, pos, fwd, up, own) -> float | None:
        """What to multiply a depth picture with. A depth network gets proportions right, not the scale; but
        where the target and the table under it are is known exactly."""
        t = self.thing
        h, w = depth.shape
        R, f = np.stack([np.cross(fwd, up), -np.asarray(up), fwd]), w / 2
        a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        ratios = []
        if fwd[2] < -0.45:                            # looking down: the table around it
            r = max(t.width, t.length or 0) / 2
            for k in (0.04, 0.07, 0.10):
                ring = np.stack([t.p[0] + (r + k) * np.cos(a), t.p[1] + (r + k) * np.sin(a), np.full(40, t.table)], 1)
                ratios += self._ratios(depth, own, (ring - pos) @ R.T, f)
        if len(ratios) < 20:                          # from afar: its front
            q = R @ (t.p - pos)
            n = max(2, int(0.25 * min(t.width, t.height) * f / max(q[2], .1)))
            u, v = f * q[0] / q[2] + w / 2, f * q[1] / q[2] + h / 2
            if q[2] < 0.15 or not (n < u < w - n and n < v < h - n):
                return None
            there = float(np.median(depth[int(v) - n:int(v) + n + 1, int(u) - n:int(u) + n + 1]))
            return (q[2] - 0.3 * t.width) / max(there, .05)
        return float(np.median(ratios))

    @staticmethod
    def _ratios(depth, own, q, f):
        h, w = depth.shape
        out = []
        for x, y, z in q:
            if z > 0.1:
                u, v = int(f * x / z + w / 2), int(f * y / z + h / 2)
                if 0 <= u < w and 0 <= v < h and not own[v, u] and depth[v, u] > 0.05:
                    out.append(z / float(depth[v, u]))
        return out

    def _map(self) -> None:
        """Fuse all pictures into the 3D map, scaled by what is known about the target NOW."""
        self.space = Space(self.thing.p)
        good = any(v[5] is not None for v in self.views)
        for depth, pos, fwd, up, own, trust in self.views[-10:]:
            if trust is not None:                     # stereo: true distances
                self.space.add(depth, pos, fwd, up, mask=own, trust=trust)
            elif not good:                            # depth model alone: squashes distances, a stopgap
                k = self._scale(depth, pos, fwd, up, own)
                if k is not None:
                    self.space.add(depth * k, pos, fwd, up, mask=own)
        self.space.add_floor_map(self.follower.grid, min(self.thing.table - 0.01, 0.97))
        self.space.around(self.thing)
        self.space.add_bumps(self.bumps)
        if self.recorder.show:
            self.recorder.show(table=self.space.height_picture(self.thing.p[2] + 0.02))

    # --- 3. choose: where to stand --------------------------------------------------------------------------
    def _body_room(self):
        self.been = (self.been + [self._at()[:2]])[-40:]
        return self.space.floor_room(self.been)

    def _steer(self) -> None:
        """Around the table the 3D map knows the floor to the centimetre, the driver's own map does not: let it
        drive by the 3D map there (once stereo has seen it from near enough)."""
        grid, s = self.follower.grid, self.space
        self.follower.planner.detail = None
        if self._away() > 2.0 or not any(v[5] is not None for v in self.views):
            return
        room_ = self._body_room()
        row, col = np.mgrid[0:grid.n, 0:grid.n]
        x, y = grid.cell_to_world(col, row)
        i = np.floor((x - s.origin[0]) / s.RES).astype(int)
        j = np.floor((y - s.origin[1]) / s.RES).astype(int)
        inside = (i >= 0) & (i < s.shape[0]) & (j >= 0) & (j < s.shape[1])
        i, j = np.clip(i, 0, s.shape[0] - 1), np.clip(j, 0, s.shape[1] - 1)
        known = (s.weight > 0)[:, :, :20].any(2)      # (looked at near the floor)
        here = inside & known[i, j]
        self.follower.planner.detail = here, here & (room_[i, j] < BODY - 0.015)

    def _choose(self):
        """All places it can be picked up from, as far as is known now, best first."""
        self._steer()
        grid, walk = self.follower.grid, self.follower.planner.distances(self._at()[:2])
        body, here = self._body_room(), self._at()[:2]

        def metres(x, y, insist, known):
            col, row = grid.world_to_cell(x, y)
            (i, j, _), inside = self.space._index(np.array([x, y, 1.0]))
            if (inside and body[i, j] < BODY + insist) or not (0 <= row < grid.n and 0 <= col < grid.n):
                return math.inf
            if math.isfinite(walk[row, col]):
                return float(walk[row, col])
            return math.inf if known else 3.0 + 2 * math.dist(here, (x, y))      # (perhaps there is one after all)
        rough = self._away() > 1.3 or not any(v[5] is not None for v in self.views)
        for shadows, margin, blind, insist, known in FROM_AFAR if rough else CARE:
            self.space.strict(shadows)
            found = search(self.space, self.thing, lambda x, y: metres(x, y, insist, known), avoid=self.tried,
                           margin=margin, blind=blind)
            if len(found.options) >= 2:
                break
        # For the person watching: does it know the floor there, or only nothing that speaks against it?
        free, detail = grid.prob() < self.follower.planner.free_thresh, self.follower.planner.detail

        def seen(x, y):
            col, row = grid.world_to_cell(x, y)
            return bool(free[row, col] or (detail is not None and detail[0][row, col]))
        self.dbg["spots"] = [[x, y, "guess" if v == "good" and not seen(x, y) else v] for (x, y), v in found.spots.items()]
        return found

    def _go(self, at) -> None:
        self._stow()
        self.dbg.update(status="walking to the best side", goal=tuple(at[:2]))
        walk = self.follower.planner.distances(self._at()[:2])
        col, row = self.follower.grid.world_to_cell(*at[:2])
        # If the way turns out much longer than it looked, stop: another side may be nearer now.
        self._watching(lambda: self.follower.goto(tuple(at[:2]), max_actions=70, log=False, arrive_m=0.06, floor=True,
                                                  max_travel=1.3 * min(float(walk[row, col]), 8.0) + 0.4))
        rest = math.dist(self._at()[:2], at[:2])
        if 0.04 < rest < 0.50:                        # forwards or backwards, whichever takes less turning
            x, y, yaw = self._at()
            way, then = (math.degrees(math.atan2(p[0] - x, p[1] - y)) for p in (at, self.thing.p))
            wrap = lambda a: (a + 180) % 360 - 180
            ahead, back = (abs(wrap(h - yaw)) + abs(wrap(then - h)) for h in (way, way + 180))
            self._turn(wrap(way + (180 if back < ahead else 0) - yaw))
            self._creep(-rest if back < ahead else rest)

    def _explore(self, at) -> bool:
        """No way to `at` is known. What closes it off may be wrong: from afar the depth model puts walls across
        an aisle. Walk to the nearest floor that can be reached and look that way. False if already there."""
        grid, here = self.follower.grid, self._at()[:2]
        walk = self.follower.planner.distances(here)
        row, col = np.nonzero(np.isfinite(walk) & (grid.prob() < 0.35))         # (floor it has really seen)
        if not len(row):
            return False
        x, y = grid.cell_to_world(col, row)
        cost = np.hypot(x - at[0], y - at[1]) + 0.15 * walk[row, col]
        for px, py in self.looked:
            cost[np.hypot(x - px, y - py) < 0.35] = np.inf
        k = int(cost.argmin())
        if not np.isfinite(cost[k]):
            return False
        spot = float(x[k]), float(y[k])
        self.looked.append(spot)
        self.log(f"  no known way there; looking from {math.dist(spot, at[:2]):.1f} m away whether there is one")
        self._stow()
        self.dbg.update(status="looking for a way round", goal=spot)
        self.follower.goto(spot, max_actions=60, log=False, arrive_m=0.12, floor=True)
        self._turn_to(at[:2])
        for turn in (0.0, 25.0, -50.0):
            self._turn(turn)
            f = self.sensor.read()
            for _ in range(3):                        # (from near it counts for more than what it saw from afar)
                grid.update(f)
        return True

    def _approach(self, at) -> None:
        """Walk most of the way, then observe again: from nearer the map is far more exact."""
        self._stow()
        self.dbg.update(status="walking nearer for a better look", goal=tuple(at[:2]))
        before = self.recorder.path_len
        self._watching(lambda: self.follower.goto(tuple(at[:2]), max_actions=40, log=False, arrive_m=0.75, floor=True))
        if self.recorder.path_len - before < 0.2:
            self._watching(lambda: self.follower.goto(tuple(at[:2]), max_actions=40, log=False, arrive_m=0.3, floor=True))
        self._turn_to(self.thing.p)
        t = self.target
        near, far = max(t.distance - t.slack, 0.2), t.distance + t.slack
        pair = getattr(self.c, "HEAD_PAIR", 0)        # (then there is no need to unfold the arm yet)
        if (pair and self._measure_walking(near, far)) or self._measure(near, far):
            t.slack = min(t.slack, 0.03 + 0.04 * self._away())
        self._know()

    def _settle(self):
        """Arrived, more or less. Which small turn or step from here makes the best of it? Does it, and
        returns the ways to take hold of the thing from there."""
        x, y, yaw = self._at()
        ahead = math.degrees(math.atan2(self.thing.p[0] - x, self.thing.p[1] - y))
        now = (yaw - ahead + 180) % 360 - 180         # how it stands already: best if that will do
        g = grasps(self.thing)
        for shadows, margin, blind, _, _ in CARE[:5]:
            self.space.strict(shadows)
            best = None
            for step in (0.0, 0.06, -0.08, 0.12, 0.18):          # (turning or stepping means folding the arm first)
                sx, sy = x + step * math.sin(math.radians(ahead)), y + step * math.cos(math.radians(ahead))
                if math.dist((sx, sy), self.thing.p[:2]) < 0.28:
                    continue
                for turn in ((now,) if abs(now) < 70 else ()) + (0.0, 30.0, -30.0, 60.0, -60.0):
                    found = ways(self.space, self.thing, g, (sx, sy, (ahead + turn) % 360), most=12,
                                 margin=margin, blind=blind)
                    if found:
                        cost = found[0].cost + 0.8 * abs(step) + 0.002 * abs(turn) + 0.1 * (len(found) < 4) \
                            + 0.15 * bool(step or turn != now)
                        if best is None or cost < best[0]:
                            best = (cost, step, turn)
                if best and step == 0.0 and best[0] < 0.4:
                    break
            if best is None:
                continue
            _, step, turn = best
            if step:                                  # (along the line to the thing: forwards, or straight back)
                self._turn_to(self.thing.p)
                self._creep(step)
            x, y, yaw = self._at()
            ahead = math.degrees(math.atan2(self.thing.p[0] - x, self.thing.p[1] - y))
            self._turn((ahead + turn - yaw + 180) % 360 - 180)
            # What was only just possible may, half a degree off, only just not be. Then less strictly from here,
            # and not turning back and forth to try the same again for every degree of care (up to ten times).
            for shadows, margin, blind, _, _ in CARE[:5]:
                self.space.strict(shadows)
                found = ways(self.space, self.thing, g, self._at(), most=40, margin=margin, blind=blind)
                if found:
                    return found
        return []

    def _creep(self, distance: float) -> None:
        if not self._arm_may_stay_out(ahead=distance):
            self._stow()
        n = max(1, round(abs(distance) / 0.04))
        for _ in range(n):
            e = self.recorder.step(self.c, "MoveAhead" if distance > 0 else "MoveBack", moveMagnitude=abs(distance) / n)
            if not e.metadata["lastActionSuccess"]:
                break

    # --- 4. look at it from above ------------------------------------------------------------------------------
    def _look_down(self, trace=True) -> bool:
        """Bring the gripper camera over the target, as straight above as there is room for."""
        t, at = self.thing, self._at()
        best = None
        for height in (0.34, 0.27, 0.42, 0.21, 0.17):
            for tilt in (0.0, 0.3, 0.6, 0.9):
                a = np.arange(0, 2 * math.pi, math.pi / 8)
                level = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
                out = math.sin(tilt) * level - math.cos(tilt) * np.array([0, 0, 1.0])
                close = np.stack([np.sin(a), -np.cos(a), 0 * a], 1)
                above = np.cross(close, out)
                eye = t.p - height * out              # the camera goes here, looking at the thing
                grip = eye - arm.CAMERA_UP * above + (arm.TO_GRIP - arm.TO_PALM - 0.012) * out
                q = arm.inverse(to_robot(grip, at), to_robot(out, at, False), to_robot(close, at, False))
                i, k = np.nonzero(~np.isnan(q[..., 0]))
                if not len(i):
                    continue
                free = room(self.space, q[i, k], at, 0.0)
                for n in np.flatnonzero(free > MARGIN):
                    cost = tilt + 1.5 * abs(height - 0.34) + 4 * max(0, 0.04 - free[n]) \
                        + 0.03 * np.abs(q[i[n], k[n]] - self.c.arm()["q"]).max()
                    if best is None or cost < best[0]:
                        best = (cost, q[i[n], k[n]])
        if best is None or not self._arm_to(best[1], 0.0, "looking at it from above"):
            return False
        if not trace:
            return True
        self._trace_outline()
        # and a stereo pair from up here: the true heights of everything around it
        f = arm.forward(self.c.arm()["q"])
        first = (self._hand_picture(), *self._hand_axes())
        for aside in (0.07, -0.07):
            s = arm.inverse(f["grip"] + aside * f["close"], f["out"], f["close"])[0]
            s = s[~np.isnan(s[:, 0])]
            if len(s) and self._arm_to(s[np.argmin(np.abs(s - self.c.arm()["q"]).max(1))]):
                second = (self._hand_picture(), *self._hand_axes())
                if self._add_stereo(*((first, second) if aside > 0 else (second, first))):
                    break
        self._know()
        return True

    def _trace_outline(self) -> None:
        """Its outline on the table, cut out of the picture from above (GrabCut): how wide it is, which way it
        lies, and where its middle really is."""
        t = self.thing
        pos, fwd, up = self._hand_axes()
        right, v = np.cross(fwd, up), t.p - pos
        z = v @ fwd
        if fwd[2] > -0.7 or z < 0.1:
            return
        side = float(self.target.size[0])             # how wide it looked from the side
        reach = max(t.width, t.length or 0, side, 0.05) / 2
        radius = reach + 0.06
        x, y, half = 0.5 + v @ right / z / 2, 0.5 - v @ up / z / 2, float(np.clip(radius / z / 2, 0.08, 0.5))
        x, y = (float(np.clip(c, half, 1 - half)) for c in (x, y))
        win = (x - half, y - half, x + half, y + half)
        pic = cv2.resize(self.c.hand_image(win), (200, 200), interpolation=cv2.INTER_AREA)
        # Every pixel's place on the level that makes the outline: the rim of something tall (it is nearest to
        # the camera), the middle of something round and low.
        level = t.p[2] + (0.4 * t.height if t.height > 0.07 else 0.0)
        c = (np.arange(200) + 0.5) / 200
        px, py = np.meshgrid(win[0] + c * 2 * half, win[1] + c * 2 * half)
        ray = fwd + (2 * px - 1)[..., None] * right - (2 * py - 1)[..., None] * up
        at = pos + ray * ((level - pos[2]) / ray[..., 2])[..., None]
        off = np.hypot(at[..., 0] - t.p[0], at[..., 1] - t.p[1])
        r = max(t.width, 0.03) / 2
        # What does the TABLE look like here? Whatever is not table is the thing, whatever colours it has.
        # (Brightness counts little: a shadow is still table.)
        lab = cv2.cvtColor(cv2.GaussianBlur(pic, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        table = lab[(off > min(r, 0.04) + 0.02) & (off < reach + 0.05)]
        usual = np.median(table, 0)
        spread = 1.5 * np.median(np.abs(table - usual), 0) + (6.0, 1.5, 1.5)
        odd = np.sqrt((((lab - usual) / spread) ** 2 * (0.5, 1.0, 1.0)).sum(-1))
        mask = np.full((200, 200), cv2.GC_PR_BGD, np.uint8)
        mask[(odd > 2.5) & (off < reach + 0.02)] = cv2.GC_PR_FGD
        mask[off < min(0.3 * r, 0.010)] = cv2.GC_FGD
        mask[off > reach + 0.035] = cv2.GC_BGD
        try:
            cv2.grabCut(pic[..., ::-1].copy(), mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8))
        self.cutout = (pic, fg)                       # (for looking into problems)
        n, label, stats, centres = cv2.connectedComponentsWithStats(fg)
        if n < 2:
            return
        k = 1 + int(np.argmin([off[label == i].min() * 100 - stats[i, 4] / 4000 for i in range(1, n)]))
        p = at[label == k][:, :2]
        turns = np.arange(0, math.pi, math.pi / 36)
        across = p @ np.stack([np.cos(turns), np.sin(turns)])
        lo, hi = np.percentile(across, 1.5, 0), np.percentile(across, 98.5, 0)
        span = hi - lo
        i = int(span.argmin())                        # narrowest across direction i, longest at right angles
        j = (i + 18) % 36
        width, length = float(span[i]), float(span[j])
        if length > 1.5 * width:                      # long: what counts is how wide it is where it is held
            here = np.abs(across[:, j] - (lo[j] + hi[j]) / 2) < 0.015
            if here.sum() > 10:
                lo[i], hi[i] = np.percentile(across[here, i], (2, 98))
                width = float(hi[i] - lo[i])
        mid = (lo[i] + hi[i]) / 2 * np.array([math.cos(turns[i]), math.sin(turns[i])]) \
            + (lo[j] + hi[j]) / 2 * np.array([math.cos(turns[j]), math.sin(turns[j])])
        moved = math.dist(mid, t.p[:2])
        if width < 0.008 or not 0.6 * side < length < max(1.9 * side, 0.14) or moved > max(0.05, 0.4 * length):
            self.log(f"  its outline from above is unclear ({width * 100:.0f} cm wide, {moved * 100:.0f} cm aside); ignoring it")
            return
        if length < 1.5 * width:                      # something compact: perhaps only its lid stood out
            width = max(width, min(side, 1.5 * length))
            length = max(length, width)
        self.outline = (float(turns[j]), length, width)
        self.target.move(mid)
        self.log(f"  from above: {width * 100:.1f} x {length * 100:.1f} cm, middle {moved * 100:.1f} cm from where I thought")

    # --- the job --------------------------------------------------------------------------------------------------
    def grab(self, box) -> dict:
        """Pick up what is in `box` (see lock). Returns {"grasped": bool, "why": str}."""
        self.dbg["status"] = "locking on to the box"
        if not self.lock(box):
            return self._result(False, "could not pin down its position")
        misses = possible = looks = lost = wide = 0
        for _ in range(self.TRIES):
            found = self._choose()
            possible = max(possible, len(found.options))
            if not found.options:
                break
            best = found.options[0]
            sides = {round(math.degrees(math.atan2(o.at[0] - self.thing.p[0], o.at[1] - self.thing.p[1])) / 45) % 8
                     for o in found.options}
            self.log(f"  {len(found.options)} of {len(found.spots)} places to stand would do, on {len(sides)} sides; "
                     f"going to the best, {math.dist(best.at[:2], self._at()[:2]):.1f} m from here")
            col, row = self.follower.grid.world_to_cell(*best.at[:2])
            if not np.isfinite(self.follower.planner.distances(self._at()[:2])[row, col]) and len(self.looked) < 4 \
                    and math.dist(best.at[:2], self._at()[:2]) > 0.3 and self._explore(best.at):
                self._turn_to(self.thing.p)
                t = self.target
                if self._measure(max(t.distance - t.slack, 0.2), t.distance + t.slack):
                    t.slack = min(t.slack, 0.03 + 0.04 * self._away())
                self._know()
                continue
            if self._away() > 1.3 and math.dist(best.at[:2], self._at()[:2]) > 0.6 and looks < 4:
                looks += 1
                self._approach(best.at)               # partly; then look and choose again, from nearer
                continue
            self._go(best.at)
            self.tried.append(tuple(best.at[:2]))     # whatever happens, not a second time
            short = math.dist(self._at()[:2], best.at[:2])
            if short > 0.25:
                self.log(f"  could not get there: {short:.2f} m short")
            if self._away() > 1.05:                   # not at the table at all: look from here, choose again
                self._turn_to(self.thing.p)
                t = self.target
                self._measure(max(t.distance - t.slack, 0.2), t.distance + t.slack)
                self._know()
                continue
            t = self.target
            at_once, sure = self.by_head < 1.7, False  # (known well enough to look at it from right above?)
            # Turned the way it will have to stand for the grab, as far as is known now: then it need not turn again
            # after looking. The arm's shoulder is on one side, so that is often not straight at the thing.
            aside = 0.0
            if at_once:
                straight = math.degrees(math.atan2(self.thing.p[0] - best.at[0], self.thing.p[1] - best.at[1]))
                aside = (best.at[2] - straight + 180) % 360 - 180
            x, y, yaw = self._at()
            self._turn((math.degrees(math.atan2(self.thing.p[0] - x, self.thing.p[1] - y)) + aside - yaw + 180) % 360 - 180)
            if at_once:
                t.slack = 0.05
                self._know()
                self._look_down()
                if self.outline is None:              # not clear from above: now the arm's way of measuring
                    was = t.p.copy()
                    sure = self._measure(t.distance - t.slack, t.distance + t.slack)
                    self._know()
                    if sure and np.linalg.norm(t.p - was) > 0.02:
                        self._look_down()
            elif self._measure(max(t.distance - t.slack, 0.2), t.distance + t.slack):
                t.slack, sure = 0.03 + 0.02 * self._away(), True
            elif t.slack > 0.16:
                self.log("  cannot make it out from here")
                self.tried.append(self._at()[:2])
                self._know()
                continue
            if not at_once:
                self._know()
                self._look_down()
            if self.outline is None and not sure and self.vague < 2:
                # Nothing to be seen where it should be, and not measured either. Grabbing all the same missed 10 of 14
                # times, and knocks it over: first look from another side.
                self.vague += 1
                self.log("  not sure enough where it is to reach for it; looking from another side first")
                continue
            options = self._settle()
            if not options:
                if self.outline is not None and self.thing.width + 0.008 > arm.OPENING:
                    wide += 1
                    if wide >= 2:                     # (one outline may be wrong: look again from elsewhere)
                        return self._result(False, f"too wide for the hand ({self.thing.width * 100:.0f} cm)")
                    self.outline = None
                    self._know()
                self.log("  seen from close by, this side does not work")
                self.tried.append(self._at()[:2])
                continue
            self.touched = False
            got = self._take(options)
            if got == "re-aimed":                     # (it may be another thing than was outlined from above)
                self.outline = None
                self.tried.pop()                      # nothing wrong with this place: it may well be the best again
                self._know()
                continue
            if got == "not there":
                self.not_it.append(self.thing.p.copy())
                return self._result(False, "close up, it is not where the hand was about to take it")
            if got == "held":
                if self._is_it():
                    return self._result(True, f"picked up on attempt {misses + 1}")
                self.not_it.append(to_map(arm.forward(self.c.arm()["q"])["grip"], self._at()))
                self._put_back()
                return self._result(False, "picked up something else and put it back")
            misses += got == "missed"
            if misses >= 3:
                break
            if (got == "missed" or self.touched) and self.find_lost is not None:
                found = self._look_for_it()
                if found is False:
                    return self._result(False, "knocked it out of sight" if got == "missed" else
                                        "touched something, and cannot see it any more")
                if found:
                    continue
            if got == "missed" or self.touched:       # it may have been nudged: find it again
                self.outline, self.by_head = None, math.inf
                if not (self._measure(0, 0, pushed=0.06) or self._measure(0, 0, pushed=0.16)):
                    lost += 1
                    if lost >= 2:                     # reaching for where it was does not help
                        return self._result(False, "touched it and cannot find it again")
                    self.tried.append(self._at()[:2])
                self._know()
            else:
                self.tried.append(self._at()[:2])
        return self._result(False, f"missed it {misses} times" if misses else
                            "there is no side from which the arm could get at it" if not possible else
                            f"tried {len(self.tried)} places, none worked")

    # --- 4a. it was knocked: where is it now, and how does it lie? ---------------------------------------------
    def _wait_until_still(self) -> None:
        """Things roll. Look until two pictures half a second apart are the same."""
        last = self._hand_picture().astype(np.int16)
        for _ in range(6):
            self._run(None, None, "waiting until it lies still", seconds=0.5)
            now = self._hand_picture().astype(np.int16)
            if (np.abs(now - last).max(-1) > 25).mean() < 0.0005:
                return
            last = now

    def _look_for_it(self):
        """After a miss: up, look down on where it was (that shows 30 cm around it), and have it boxed once more
        (in the app by GPT). It may have fallen over or rolled away, so nothing of its old place and shape is kept.
        True: found, and known anew. False: it is not there. None: could not look."""
        self.outline = self.confirmed = None
        if not self._look_down(trace=False):
            return None
        self._wait_until_still()
        pic, (pos, fwd, up) = self._hand_picture(), self._hand_axes()
        box = self.find_lost(pic, (0.0, 0.0, 1.0, 1.0), self.chosen)
        if box is None:
            return False
        t, table, was = self.target, self.thing.table, self.thing.p.copy()
        shot = Shot.make(pic, pos, fwd, up)
        px = np.asarray(box, float) * np.tile([pic.shape[1], pic.shape[0]], 2)

        def on_table(uv, z):                          # where that line of sight comes down to height z
            ray = shot.ray(uv)
            return pos + ray * ((z - pos[2]) / min(ray[2], -0.2))
        a, b = on_table(px[:2], table + 0.02), on_table(px[2:], table + 0.02)
        small = float(np.clip(np.abs(a - b)[:2].min(), 0.02, 0.15))
        t = self.target = Target(shot, px)
        t.p, t.slack, t.unsure = on_table((px[:2] + px[2:]) / 2, table + small / 2), 0.05, False
        self.thing = Thing(t.p.copy(), min(small, arm.OPENING - 0.015), min(small, 0.10))
        self.views = self.views[-4:]                  # (older pictures show it where it no longer is)
        self._map()
        if self._look_down():                         # its outline, and true heights by stereo
            top = self._stereo_distance(0.10, 0.60)
            if top is not None:
                z = float(np.clip(t.at(top)[2], table + 0.012, table + 0.30))
                t.p = on_line(t.ref.pos, t.line, np.array([*t.p[:2], (table + z) / 2]))
                self._know()
        self.by_head, self.cut = 1.0, False
        moved = float(np.linalg.norm(t.p[:2] - was[:2]))
        if moved > 0.04:
            self.tried = []                           # what did not work for the old place may for the new one
        self.log(f"  found it again {moved * 100:.0f} cm from where it was, about {self.thing.width * 100:.0f} cm wide "
                 f"and {self.thing.height * 100:.0f} cm high as it lies now")
        return True

    # --- 4b. aim: is the hand about to take the right thing, at the right spot? ----------------------------
    REAIM = 3                                         # corrections per try
    AIM_OK = 0.025                                    # metres from where the hand aims to the middle of the box, plus
                                                      # a fifth of its size (seen at a slant, a box's middle is not
                                                      # quite its middle); the fingers allow for more than that

    def _aim(self) -> str:
        """A close-up from the hand camera, nothing in the hand and nothing in the way, and the target's box in it
        (in the app from GPT). "yes", "re-aimed" (corrected: look again from there) or "not there"."""
        p = self.thing.p
        if self.look_close is None or (self.confirmed is not None and np.linalg.norm(p - self.confirmed) < 0.02):
            return "yes"
        pos, fwd, up = self._hand_axes()
        v = p - pos
        z = v @ fwd
        if z < 0.05:
            return "yes"
        x, y = 0.5 + v @ np.cross(fwd, up) / z / 2, 0.5 - v @ up / z / 2
        half = float(np.clip(0.75 * max(self.thing.width, self.thing.height, 0.06) / z, 0.1, 0.5))  # ~3x its size
        cx, cy = (float(np.clip(c, half, 1 - half)) for c in (x, y))
        win = (cx - half, cy - half, cx + half, cy + half)
        self.dbg["status"] = "a close look: is it the right thing?"
        pic = self._hand_picture(win)
        box = self.look_close(pic, win, self.chosen)
        if box is None:
            # (Going on regardless was tried, as GPT wrongly says "no" to 5% of such pictures: it took a glass for an egg.)
            self.log("  close up, there is no such thing where the hand is about to take it")
            return "not there"
        shot = Shot.make(pic, pos, fwd, up, win)
        px = np.asarray(box, float) * np.tile([pic.shape[1], pic.shape[0]], 2)
        seen = shot.ray((px[:2] + px[2:]) / 2)
        off = float(np.linalg.norm(np.cross(v, seen)))
        self.log(f"  close up, the middle of its box is {off * 100:.1f} cm from where the hand aims")
        cut = min(box) < 0.01 or max(box) > 0.99      # partly outside the picture: its size is not known yet
        whole_at_last, self.cut = self.cut and not cut, cut
        if off < self.AIM_OK + 0.2 * max(self.thing.width, self.thing.height) and not whole_at_last:
            self.confirmed = p.copy()
            return "yes"
        self.reaimed += 1
        if self.reaimed > self.REAIM:
            self.log("  still not where the hand aims")
            return "not there"
        # No new measurement (pictures from other places look too different from one taken this close: 19 of 25 failed):
        # its height is known, the box tells the direction. The next close-up, from the new place, checks that.
        t = self.target = Target(shot, px)
        t.p, t.slack = on_line(pos, seen, p), 0.05
        self.log(f"  aiming anew: {np.linalg.norm(t.p - p) * 100:.0f} cm from where I thought")
        return "re-aimed"

    # --- 5. check: is it the right thing? ----------------------------------------------------------
    def _held_middle(self, q):
        return to_map(arm.forward(q)["grip"], self._at()) + self.lifted[2]

    def _in_picture(self, p):
        """Where world point `p` is in the head camera's picture (0..1), or None if it is not in it."""
        pos, fwd, up = self._head_axes()
        v = p - pos
        z = v @ fwd
        if z < 0.15:
            return None
        x, y = 0.5 + v @ np.cross(fwd, up) / z / 2, 0.5 - v @ up / z / 2
        return (x, y, z) if 0.05 < x < 0.95 and 0.05 < y < 0.95 else None

    def _hidden(self, q) -> float:
        """How much of what the hand holds the arm's own parts hide from the head camera, with the joints at `q`."""
        pos, mid, w, h = self._head_axes()[0], self._held_middle(q), self.thing.width, self.thing.height
        across = np.cross(mid - pos, [0, 0, 1.0])
        across /= np.linalg.norm(across)
        s = np.linspace(-0.4, 0.4, 5)[:, None]
        points = np.vstack([mid + s * w * across, mid + s * [0, 0, h]])
        c, r = arm.balls(q, self.c.arm()["open"])
        c, r = to_map(c, self._at()) - pos, r + 0.012            # (balls are a rough fit of the parts)
        ray = points - pos
        far = np.linalg.norm(ray, axis=1)
        d = ray / far[:, None]
        t = d @ c.T                                   # (points, balls): how far along each line of sight
        off = np.linalg.norm(c[None] - t[..., None] * d[:, None], axis=2)
        return float(((t > 0) & (t < far[:, None] - 0.01) & (off < r[None])).any(1).mean())

    SHOWN = 0.32                                      # metres around the hand in the picture for the check
    HIDDEN = 0.6                                      # a head picture with more of it hidden by the arm is no help

    def _hand_seen(self):
        """Close-up from the head camera of what the hand holds; None if it is not in its picture."""
        seen = self._in_picture(self._held_middle(self.c.arm()["q"]))
        if seen is None:
            return None
        x, y, z = seen
        half = float(np.clip(max(self.SHOWN, 1.5 * self.thing.height) / z / 4, 0.06, 0.5))
        x, y = float(np.clip(x, half, 1 - half)), float(np.clip(y, half, 1 - half))
        return self.c.zoom_image((x - half, y - half, x + half, y + half))

    def _hand_window(self):
        """The part of the hand camera's picture with what the fingers hold in it (that is low in the picture: the
        camera sits above the fingers): zoomed in on that, it is sharper."""
        pos, fwd, up = self._hand_axes()
        v = self._held_middle(self.c.arm()["q"]) - pos
        z = v @ fwd
        if z < 0.03:
            return (0.0, 0.0, 1.0, 1.0)
        x, y = 0.5 + v @ np.cross(fwd, up) / z / 2, 0.5 - v @ up / z / 2
        half = float(np.clip(max(self.thing.width, self.thing.height) / z / 2 / 1.2, 0.2, 0.5))
        x, y = (float(np.clip(c, half, 1 - half)) for c in (x, y))
        return (x - half, y - half, x + half, y + half)

    def _is_it(self) -> bool:
        """Ask (in the app: GPT) whether it is the right thing, with a picture from the hand's own camera (it looks
        along the fingers) and one from the head, holding it up where the arm hides least of it."""
        if self.check is None:
            return True
        # Higher up, as a person would hold it up to look at it: from above the arm's own links hide what the hand
        # holds. But all the way up they are at eye level. So: the height at which they hide the least of it.
        # Straight up is the way most likely free; something above (a cabinet) just stops it.
        q = self.c.arm()["q"]
        lifts = np.linspace(q[0], arm.HIGH[0], 9)
        score = [self._hidden(np.r_[z, q[1:]]) + (self._in_picture(self._held_middle(np.r_[z, q[1:]])) is None)
                 for z in lifts]
        best = lifts[int(np.argmin(score))]
        if best > q[0] + 0.01:
            path, times = motion.timed(np.array([q, np.r_[best, q[1:]]]), 0.6)
            self._run(path, times, "lifting it to look at it", seconds=0.3, give=0.8)
            self.lifted = (np.vstack([self.lifted[0], self.c.arm()["q"]]), *self.lifted[1:])
        pics = [self._hand_picture(self._hand_window())]
        head = self._hand_seen() if min(score) < self.HIDDEN else None
        if head is not None:
            pics.append(head)
        self.log(f"  looking at what the hand holds: " + (f"also from the head ({min(score) * 100:.0f}% hidden by "
                 f"the arm)" if head is not None else "the head cannot see it, only the hand's camera" +
                 (f" ({min(score) * 100:.0f}% hidden by the arm)" if min(score) < 1 else " (out of its picture)")))
        self.dbg["status"] = "is it the right thing?"
        ok = bool(self.check(pics))
        self.log(f"  what the hand holds: {'the right thing' if ok else 'SOMETHING ELSE'}")
        return ok

    def _put_back(self) -> None:
        """Down the way it came up, let go, and out the way the hand went in: both were free a moment ago."""
        up, way_in, _ = self.lifted
        q = self.c.arm()["q"]
        path, times = motion.timed(np.vstack([q, up[::-1]]), 0.6)
        self._run(path, times, "putting it back", seconds=0.3, give=0.8)
        self._run(None, None, open=arm.OPENING, seconds=0.5)
        self._retreat(way_in)
        self.touched = True

    def put_back(self) -> None:
        """Set down what the hand holds, where it was, and fold the arm."""
        self._put_back()
        self.lifted = None
        # It may not stand quite where it stood before (once 12 cm off), and the map knows it only there: so first straight
        # up, clear of what stands on the counter, then fold. (Folded at once, the arm swept a mug a metre along.)
        q = self.c.arm()["q"]
        up = q.copy()
        up[0] = min(q[0] + 0.18, arm.HIGH[0])
        if up[0] > q[0] + 0.02:
            path, times = motion.timed(np.array([q, up]), 0.5)
            self._run(path, times, "lifting the hand clear", seconds=0.1, give=0.6)
        self._stow()

    def step_back(self) -> bool:
        """Away from the table, to floor from which to see the thing from a new side, and turn to it."""
        self._stow()
        self.follower.planner.detail = None
        grid, here, (tx, ty) = self.follower.grid, self._at()[:2], self.thing.p[:2]
        self.seen_from.append(here)
        walk = self.follower.planner.distances(here)
        row, col = np.nonzero(np.isfinite(walk) & (grid.prob() < 0.35))
        x, y = grid.cell_to_world(col, row)
        away = np.hypot(x - tx, y - ty)
        ok = (away > 1.1) & (away < 2.3)
        if not ok.any():
            return False
        x, y, far = x[ok], y[ok], walk[row, col][ok]
        side = np.arctan2(x - tx, y - ty)
        new = np.full(len(x), math.pi)                # how different a view it is from all before
        for px, py in self.seen_from:
            new = np.minimum(new, np.abs((side - math.atan2(px - tx, py - ty) + math.pi) % (2 * math.pi) - math.pi))
        k = int((far - 1.5 * np.minimum(new, 1.5)).argmin())
        self.dbg.update(status="stepping back to look at it from another side", goal=(float(x[k]), float(y[k])))
        self.follower.goto((float(x[k]), float(y[k])), max_actions=60, log=False, arrive_m=0.15, floor=True)
        self.seen_from.append(self._at()[:2])
        self._turn_to((tx, ty))
        return True

    def _result(self, ok, why) -> dict:
        self.follower.planner.detail = None
        self.log(f"  grabber: {'GOT IT' if ok else 'failed'} -- {why}")
        return {"grasped": ok, "why": why}

    def _take(self, options) -> str:
        """Go through the ways to take hold until one has a free path. "held", "missed" or "blocked"."""
        g, at = grasps(self.thing), self._at()
        for o in options[:5]:
            # Come in with the hand as wide open as there is room for: from above, the pump of a soap bottle may be
            # all that was seen of it, and a hand opened for that pushes the bottle over.
            hand = next((w for w in (arm.OPENING, (arm.OPENING + o.gap) / 2) if w > o.gap and
                         room(self.space, np.array([o.q_before, o.q]), at, w).min() > MARGIN), o.gap)
            if not self._arm_to(o.q_before, hand, "reaching for it"):
                continue
            aim = self._aim()
            if aim != "yes":
                return aim
            grip, out, close = g.grip[o.grasp], g.out[o.grasp], g.close[o.grasp]
            now = self.c.arm()["q"]
            ahead = to_map(arm.forward(now)["grip"], at)
            inside = False
            for aside in (0.0, 0.018, -0.018):        # a fingertip on its rim? feel a little to either side
                shift = aside * close
                last = motion.straight(np.array([ahead + shift, grip + shift]), out, close, at, now)
                if last is None:
                    continue
                path, times = motion.timed(last, 0.6)
                if self._run(path, times, "closing in", seconds=0.2, give=0.8)["stopped"] is None:
                    inside, grip = True, grip + shift
                    break
                self.touched = True
                tip = to_map(arm.forward(self.c.arm()["q"])["grip"], at)
                wedged = self.c.arm()["open"] > hand + 0.003    # it pushes the fingers apart
                if wedged or np.linalg.norm(tip - (grip + shift)) < REACH_ENOUGH:
                    # The fingers are round it already and it is a tight fit: backing off would drag it along
                    # (a mug went over the edge like that). Close the hand here.
                    self.log(f"  touched it, {'a tight fit' if wedged else 'nearly all the way there'}; closing the hand here")
                    inside, grip = True, tip
                    break
                self.log(f"  touched something {np.linalg.norm(tip - grip - shift) * 100:.1f} cm short of the grip; backing off")
                self._retreat(path)
            if not inside:
                continue
            path_in = path                            # (the way in: also the way out)
            self._run(None, None, "closing the hand", open=0.0, seconds=0.9)
            here = self.c.arm()["q"]
            up = motion.straight(np.array([grip, grip + [0, 0, 0.12]]), out, close, at, here)
            if up is None:
                up = np.array([here, np.r_[min(here[0] + 0.12, arm.HIGH[0]), here[1:]]])
            path, times = motion.timed(up, 0.6)
            gap = self._run(path, times, "lifting it", seconds=0.8)["open"]
            self.log(f"  fingers stopped {gap * 100:.1f} cm apart")
            if gap > 0.006:                           # something is between the fingers
                self.lifted = (up, path_in, self.thing.p - grip)       # (+ where its middle is, from the grip)
                return "held"
            self._run(None, None, open=arm.OPENING, seconds=0.5)
            return "missed"
        self.log("  found no free path for the arm from here")
        return "blocked"


def chosen_picture(c, box):
    """A close-up of what is in `box` in the fixed camera's current picture, the box drawn in it and enough around it
    to tell it from its neighbours: shows GPT later on what it was that it chose."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = box
    half = float(np.clip(2.5 * max(x1 - x0, y1 - y0), 0.1, 0.5))
    cx, cy = (float(np.clip(v, half, 1 - half)) for v in ((x0 + x1) / 2, (y0 + y1) / 2))
    im = Image.fromarray(c.zoom_image((cx - half, cy - half, cx + half, cy + half)))
    n, gap = im.width / (2 * half), 0.01 * im.width
    ImageDraw.Draw(im).rectangle([(x0 - cx + half) * n - gap, (y0 - cy + half) * n - gap,
                                  (x1 - cx + half) * n + gap, (y1 - cy + half) * n + gap],
                                 outline=(255, 0, 255), width=max(2, im.width // 200))
    return np.asarray(im)


def pick_up(new_grabber, box, look, again: int = 1, check=None, look_close=None, find_lost=None) -> dict:
    """Grab what is in `box`; if that fails, do what a person would: step back, look from another side and start
    afresh, with nothing carried over but where it was tried from. (Of the grabs that fail, nearly half work the
    next time: a path that brushed something, one poor measurement.) `look()` = a new box in the CURRENT picture
    of the fixed camera, or None if the thing is not in it: in the app one more question to GPT. `check(picture)`:
    is what the hand holds the right thing? `look_close(close-up, window, chosen_picture)`: the target's box in a
    close-up from the hand camera, or None. `find_lost(picture, window, chosen_picture)`: the same from a little higher
    up, after the hand has knocked it. (All in the app GPT; None: no such check.)"""
    g = new_grabber()
    g.check, g.look_close, g.find_lost = check, look_close, find_lost
    got = g.grab(box)
    for _ in range(again):
        if got["grasped"] or g.thing is None:
            break
        box = None
        for _ in range(3):
            if not g.step_back():
                break
            box = look()
            if box is not None:
                break
        if box is None:
            got["why"] += "; cannot see it any more"
            break
        g.log("  second try, from the start")
        first, views_from = got["why"], g.seen_from
        not_it = g.not_it
        g = new_grabber()
        g.seen_from, g.check, g.look_close, g.not_it, g.find_lost = views_from, check, look_close, not_it, find_lost
        got = g.grab(box)
        got.update(why=f"{got['why']} (second try; first: {first})", tries=2)
    return got
