"""The grabbing subsystem: "pick up what is in THIS box". It gets one box in one picture and does the
rest alone -- no language model, no depth model.

    lock on to the box -> measure its position by moving the gripper camera up and down -> walk up,
    re-finding the same patch after every few steps -> measure again up close -> line up -> reach
    over, lower, close, lift -> check the finger gap

Whoever calls it decides WHAT to grab; HOW is decided here. It reports failure honestly: lost the
object, can't reach it, or closed on nothing.
"""

from __future__ import annotations

import math

import numpy as np

from robot.arm import LIFT, OPENING, REACH
from robot.perception import localize_box
from robot.track import Shot, Target

OVER = 0.16                                           # carry the hand this far above the grab height
TOP = LIFT[1]                                         # hand height while walking: best view


class Grabber:
    def __init__(self, c, sensor, follower, recorder, dbg=None, log=print) -> None:
        self.c, self.sensor, self.follower, self.recorder = c, sensor, follower, recorder
        self.dbg = dbg if dbg is not None else {}
        self.log = log
        self.target: Target | None = None

    # --- filming --------------------------------------------------------------------
    def _film(self) -> None:
        if self.recorder.debug_compose is None:
            return
        from PIL import Image, ImageDraw
        hand, main = (Image.fromarray(p).resize((320, 320)) for p in
                      (self.c.hand_image(), self.c.last_event.frame))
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

    def _arm(self, status=None, **kw):
        if status:
            self.dbg["status"] = status
        return self.c.move_arm(film=self._film if self.recorder.debug_compose else None, **kw)

    # --- pictures with known camera positions -------------------------------------------
    def _world(self, v, point=True):
        """(right, forward, up) from the robot's centre -> map coordinates, by its own position."""
        x, z, yaw = self.sensor.pose_now()
        a = math.radians(yaw)
        return np.array([v[0] * math.cos(a) + v[1] * math.sin(a) + x * point,
                         -v[0] * math.sin(a) + v[1] * math.cos(a) + z * point, v[2]])

    def _hand_axes(self):
        pos, fwd, up = self.c.hand_camera()
        return self._world(pos), self._world(fwd, False), self._world(up, False)

    def _head_axes(self):
        return (self._world([0, 0, self.sensor.cam_height]), self._world([0, 1, 0], False),
                np.array([0, 0, 1.0]))

    def _shot(self, around=None, half=0.5) -> Shot:
        """Gripper-camera picture; a close-up (of size 2 x `half`) around a map point if given."""
        pos, fwd, up = self._hand_axes()
        win = (0.0, 0.0, 1.0, 1.0)
        if around is not None and half < 0.5:
            v = around - pos
            z = max(v @ fwd, 0.05)
            x = np.clip(0.5 + (v @ np.cross(fwd, up)) / z / 2, half, 1 - half)
            y = np.clip(0.5 - (v @ up) / z / 2, half, 1 - half)
            win = (x - half, y - half, x + half, y + half)
        pic = self.c.hand_image(win)
        if self.recorder.show:
            self.recorder.show(hand=pic)
        return Shot.make(pic, pos, fwd, up, win)

    def _close(self) -> float:
        """Close-up size that keeps the target a good ~150 pixels big at any distance."""
        d = np.linalg.norm(self.target.p - self._hand_axes()[0])
        return float(np.clip(1.1 * max(*self.target.size, 0.06) / d, 0.14, 0.5))

    # --- knowing exactly where it is -----------------------------------------------------
    def lock(self, box) -> bool:
        """`box` = [x0, y0, x1, y1] (0..1) in the fixed camera's CURRENT picture."""
        x0, y0, x1, y1 = box
        half = float(np.clip(1.6 * max(x1 - x0, y1 - y0), 0.12, 0.5))
        cx, cy = (float(np.clip(v, half, 1 - half)) for v in ((x0 + x1) / 2, (y0 + y1) / 2))
        win = (cx - half, cy - half, cx + half, cy + half)
        pic = self.c.zoom_image(win)
        n = pic.shape[0] / (2 * half)
        ref = Shot.make(pic, *self._head_axes(), win)
        self.target = Target(ref, [(x0 - win[0]) * n, (y0 - win[1]) * n,
                                   (x1 - win[0]) * n, (y1 - win[1]) * n])
        guess = ref.pos + 2.4 * ref.ray(self.target._middle)
        return self._measure((TOP, 1.38, 1.30, 1.20, 1.08), guess, 0.25)

    def _measure(self, heights, around=None, half=None, within=None) -> bool:
        """`within`: only refine -- the known distance is right to this many metres."""
        shots = []
        for h in heights:
            self._arm("measuring: same patch, different camera heights", lift=h, reach=0.0, open=OPENING,
                      seconds=0.5)
            shots.append(self._shot(self.target.p if around is None else around,
                                    self._close() if half is None else half))
        limits = {}
        if within:
            d = np.linalg.norm(self.target.p - self.target.ref.pos)
            limits = {"near": max(d - within, 0.2), "far": d + within}
        ok = self.target.measure(shots, **limits)
        if ok:
            w, h = self.target.size
            self.log(f"  measured: {self._away():.2f} m away, {self.target.p[2]:.3f} m high, about "
                     f"{w * 100:.0f} x {h * 100:.0f} cm (match {self.target.quality:.2f})")
        else:
            self.log(f"  could not measure it (match {self.target.quality:.2f})")
        return ok

    def _relative(self):
        """(distance, degrees to the right) of the target from the robot's centre and nose."""
        x, z, yaw = self.sensor.pose_now()
        dx, dz = self.target.p[0] - x, self.target.p[1] - z
        return math.hypot(dx, dz), (math.degrees(math.atan2(dx, dz)) - yaw + 180) % 360 - 180

    def _away(self):
        return self._relative()[0]

    def _turn_to_it(self, tolerance=0.3) -> None:
        turn = self._relative()[1]
        if abs(turn) > tolerance:
            self.recorder.step(self.c, "RotateRight" if turn > 0 else "RotateLeft", degrees=abs(turn))

    def _follow(self, search=0.12) -> bool:
        if self.target.follow(self._shot(self.target.p, self._close()), search):
            return True
        return False

    # --- the job ---------------------------------------------------------------------------
    def grab(self, box) -> dict:
        """Pick up what is in `box` (see lock). Returns {"grasped": bool, "why": str}."""
        self.dbg["status"] = "locking on to the box"
        if not self.lock(box) and not self._rough_guess(box):
            return self._result(False, "could not pin down its position")
        for attempt in range(4):
            self._walk_up()
            if not self._measure_up_close():
                return self._result(False, "could not measure it up close")
            away = self._away()
            self._turn_to_it()
            shift = away - float(np.clip(away, 0.42, REACH - 0.04))
            if abs(shift) > 0.01:
                moved = self._creep(shift)
                if self._away() > REACH - 0.04:
                    moved += self._slide_along()
                if self._away() > REACH - 0.02:       # the map knows the obstacle now: another way in
                    self.log(f"  blocked {self._away():.2f} m from it")
                    continue
                if abs(moved) > 0.12 and not self._measure_up_close():
                    return self._result(False, "could not measure it up close")
                self._turn_to_it()
            width = self.target.size[0]
            if width > OPENING + 0.02:
                return self._result(False, f"too wide for the gripper (about {width * 100:.0f} cm)")
            if self._take():
                return self._result(True, f"picked up on attempt {attempt + 1}")
            self.log("  closed on nothing; measuring again")
            self.target.slack = 0.15                  # it may have been nudged
            self._arm(lift=TOP, reach=0.0, open=OPENING, seconds=1.2)
        return self._result(False, "missed it" if self._away() <= REACH else
                            f"could not get closer than {self._away():.2f} m")

    def _rough_guess(self, box) -> bool:
        """Too plain or shiny to measure from afar: walk toward where the DEPTH MODEL puts it, and
        measure properly from closer."""
        det = localize_box(box, "target", self.sensor.read())
        if det is None:
            return False
        t = self.target
        ray = t.ref.ray(t._middle)
        t.p = t.ref.pos + ray * det.distance / math.hypot(ray[0], ray[1])
        t.rays, t.slack = [(t.ref.pos, ray)], 0.1 + 0.2 * det.distance
        self.log(f"  using the depth model's rough distance for now: {det.distance:.1f} m")
        return True

    def _measure_up_close(self) -> bool:
        """Exact position from here. Re-finds the patch if possible; the old picture of it may be from
        a very different angle, so otherwise starts afresh at the known spot."""
        self._turn_to_it(2.0)
        self._arm("measuring up close", lift=TOP, reach=0.0, open=OPENING, seconds=0.5)
        if not self._follow():
            self.target.reframe(self._shot(self.target.p, self._close()))
        # The walk has already pinned it down from many sides; one close look only refines that.
        before, slack = self.target.p.copy(), self.target.slack
        ok = self._measure((1.42, 1.36, 1.22, 1.14, 1.06), within=0.05 if slack <= 0.1 else slack)
        if not ok:
            self.target.p = before
            return slack <= 0.1
        self.target.slack = 0.08
        return True

    def _result(self, ok, why) -> dict:
        self.log(f"  grabber: {'GOT IT' if ok else 'failed'} -- {why}")
        return {"grasped": ok, "why": why}

    def _creep(self, distance: float) -> float:
        """Straight ahead (or back) in 5 cm steps until there, or until the bumper touches something."""
        done, n = 0.0, max(1, round(abs(distance) / 0.05))
        for _ in range(n):
            e = self.recorder.step(self.c, "MoveAhead" if distance > 0 else "MoveBack",
                                   moveMagnitude=abs(distance) / n)
            if not e.metadata["lastActionSuccess"]:
                if distance > 0:
                    self.follower.grid.mark_bump(self.sensor.read().pose)
                break
            done += distance / n
        return done

    def _slide_along(self) -> float:
        """Up against a counter at an angle: sidle along its edge for as long as that gets closer to
        the target, then face it and close in again -- until square to it, or in reach."""
        total = 0.0
        for _ in range(6):
            start = self._away()
            for off in (45, -45, 70, -70, 88, -88):   # gentlest sideways direction that is open
                self._turn_to_it()
                self.recorder.step(self.c, "RotateRight" if off > 0 else "RotateLeft", degrees=abs(off))
                last = self._away()
                while last > REACH - 0.06:
                    e = self.recorder.step(self.c, "MoveAhead", moveMagnitude=0.05)
                    if not e.metadata["lastActionSuccess"]:
                        break
                    total += 0.05
                    if self._away() > last - 0.004:   # no longer getting closer: square to it
                        last = self._away()
                        break
                    last = self._away()
                if start - last > 0.02:
                    break
            self._turn_to_it()
            if last > REACH - 0.06:
                total += self._creep(last - (REACH - 0.06))
            if self._away() <= REACH - 0.04 or start - self._away() < 0.015:
                break
        self.log(f"  slid along the edge: now {self._away():.2f} m away")
        return total

    def _walk_up(self) -> None:
        """Drive to within reach, a few moves at a time, re-finding the target after each leg."""
        self._arm("walking up, eyes on the target", lift=TOP, reach=0.0, seconds=0.6)
        stalled = 0
        for _ in range(16):
            before = self.recorder.path_len
            goal = (float(self.target.p[0]), float(self.target.p[1]))
            self.dbg.update(status="walking up, eyes on the target", goal=goal)
            res = self.follower.goto(goal, max_actions=20, log=False, arrive_m=0.45,
                                     beside=(0.4, 0.72, 0.5), max_travel=0.5, spot_tol=0.13)
            self._turn_to_it(2.0)
            self._follow()                            # (no match, no change: it hasn't moved)
            # "Arrived" may only mean: at the edge of the floor seen so far. Keep going until the
            # target is in reach or two legs in a row go nowhere.
            stalled = stalled + 1 if self.recorder.path_len - before < 0.1 else 0
            if self._away() < 0.75 or stalled >= 2 or (stalled and res["status"] == "no_path"):
                break
        self.log(f"  walked up: {self._away():.2f} m away (match {self.target.quality:.2f})")

    def _take(self) -> bool:
        height, away = float(self.target.p[2]), self._away()
        self._arm("reaching over it", lift=height + OVER, open=OPENING, reach=0.0, seconds=1.2)
        self._arm(reach=away, seconds=1.5)
        self._arm("lowering", lift=height, seconds=1.0)
        self._arm("closing", open=0.0, seconds=0.8)
        self._arm("lifting", lift=height + OVER, seconds=1.2)
        gap = self._arm("pulling back", reach=0.25, seconds=1.5)["open"]
        self.log(f"  fingers stopped {gap * 100:.1f} cm apart")
        if gap > 0.012:
            self._arm("holding it", seconds=1.0)
            return True
        return False
