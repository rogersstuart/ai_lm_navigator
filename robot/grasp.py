"""The grabbing subsystem: "pick up what is in THIS box". It gets one box in one picture and does the
rest alone -- no language model. The depth model shows what is around the target; its exact place is measured.

    lock on to the box -> measure how far away the thing is, by moving the gripper camera up and down ->
    map what stands around it, and choose the side from which the arm has a clear way (robot/clutter.py) ->
    walk there, round the table if need be -> measure again from close by, on the same line of sight ->
    reach over, lower, close, lift -> check the finger gap

Whoever calls it decides WHAT to grab; HOW is decided here. It reports failure honestly: could not
measure it, can't reach it from any side, or closed on nothing.
"""

from __future__ import annotations

import math

import numpy as np

from robot.arm import LIFT, OPENING, REACH, STOWED
from robot.clutter import Clutter
from robot.perception import localize_box
from robot.track import Shot, Target

OVER = 0.16                                           # carry the hand this far above the grab height
SPARE = 0.04                                          # how much wider than the thing the hand opens
TOP = LIFT[1]                                         # hand height while walking: best view


class Grabber:
    def __init__(self, c, sensor, follower, recorder, dbg=None, log=print) -> None:
        self.c, self.sensor, self.follower, self.recorder = c, sensor, follower, recorder
        self.dbg = dbg if dbg is not None else {}
        self.log = log
        self.target: Target | None = None
        self.views: list = []                         # depth pictures of the table: (depth, pos, fwd, up)
        self.clutter: Clutter | None = None
        self.end_on = None                            # direction a long thing was seen from crosswise
        self.strict = True                            # only stand where the arm's way looks clear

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

    def _shot(self, near: float, far: float) -> Shot:
        """Gripper-camera picture, zoomed in as far as possible while the target stays in it wherever it
        is between `near` and `far` on its line of sight."""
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
        pic = self.c.hand_image(win)
        if self.recorder.show:
            self.recorder.show(hand=pic)
        return Shot.make(pic, pos, fwd, up, win)

    # --- knowing exactly where it is -----------------------------------------------------
    def lock(self, box) -> bool:
        """`box` = [x0, y0, x1, y1] (0..1) in the fixed camera's CURRENT picture."""
        x0, y0, x1, y1 = box
        half = float(np.clip(1.6 * max(x1 - x0, y1 - y0), 0.06, 0.5))
        cx, cy = (float(np.clip(v, half, 1 - half)) for v in ((x0 + x1) / 2, (y0 + y1) / 2))
        win = (cx - half, cy - half, cx + half, cy + half)
        pic = self.c.zoom_image(win)
        n = pic.shape[0] / (2 * half)
        ref = Shot.make(pic, *self._head_axes(), win)
        t = self.target = Target(ref, [(x0 - win[0]) * n, (y0 - win[1]) * n,
                                       (x1 - win[0]) * n, (y1 - win[1]) * n])
        # Roughly how far? Only to know where to point and zoom the gripper camera.
        det = localize_box(box, "target", self.sensor.read())
        flat = math.hypot(t.line[0], t.line[1])
        guess = float(np.clip(det.distance / flat, 0.6, 5.0)) if det is not None else None
        tries = [(0.55 * guess, 1.8 * guess)] if guess else []
        for near, far in (*tries, (0.6, 5.0)):
            if self._measure(near, far):
                t.slack = 0.03 + 0.05 * t.distance
                return True
        if guess is None:
            return False
        t.p, t.slack = t.at(guess), 0.35 * guess      # too plain or shiny from here: try from closer
        t.unsure = True
        self.log(f"  using the depth model's rough distance for now: {guess * flat:.1f} m")
        return True

    def _measure(self, near: float, far: float, pushed: float = 0.0) -> bool:
        """Photograph the target from several heights and work out its distance, which is somewhere in
        `near`..`far` along the line of sight. `pushed`: it may have moved aside by so much."""
        t = self.target
        height = float(t.p[2]) if t.p is not None else 0.95
        shots = []
        for lift in self._camera_heights(height, (near + far) / 2):
            self._arm("measuring: same thing, different camera heights", reach=0.0, open=OPENING, seconds=0.5,
                      lift=lift)
            shots.append(self._shot(near, far))
        ok = t.recentre(shots, pushed) if pushed else t.measure(shots, near, far)
        if ok:
            w, h = t.size
            self.log(f"  measured: {self._away():.2f} m away, {t.p[2]:.3f} m high, about "
                     f"{w * 100:.0f} x {h * 100:.0f} cm (match {t.quality:.2f})")
        else:
            self.log(f"  could not measure it (match {t.quality:.2f})")
        return ok

    def _camera_heights(self, height: float, distance: float) -> list[float]:
        """Five heights of the hand from which to photograph the target (`height` = how high it is,
        `distance` = roughly how far along the line of sight). They are chosen to look at it at about the
        same downward angle as the original picture did: from steeper above, a cup looks different."""
        t = self.target
        flat = math.hypot(t.line[0], t.line[1])
        away = (distance * flat if t.p is None else self._away()) - 0.12           # the camera is ahead
        middle = height + away * -t.line[2] / flat
        span = float(np.clip(0.2 * away, 0.16, 0.4))  # enough up and down to tell the distance
        top = min(middle + span / 2, TOP)
        low = max(top - span, height + 0.1, LIFT[0])
        return [float(h) for h in np.linspace(min(max(top, low + span), TOP), min(low, TOP), 5)]

    def _measure_again(self, pushed: float = 0.0) -> bool:
        """From here, within what is already known. Keeps the old position if that was good enough."""
        self._turn_to_it(2.0)
        t = self.target
        d = t.distance
        if self._measure(max(d - t.slack, 0.2), d + t.slack, pushed):
            t.slack = 0.03 + 0.02 * self._away()
            return True
        return t.slack <= 0.16 and not pushed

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

    # --- which side to grab it from ----------------------------------------------------------
    def _look_at_table(self, close=False) -> None:
        """Map what stands around the target, from the fixed and the gripper camera; `close`: afresh,
        from the gripper camera only."""
        raw = getattr(self.sensor.depth_source, "raw", None)
        if raw is None:
            return
        self._turn_to_it(8.0)
        if close:
            self.views = []
        else:
            self._stow()                              # a raised arm is in the middle of the main camera's view
            self.views.append((raw(self.c.last_event.frame), *self._head_axes()))
        self._arm("looking what stands around it", lift=TOP, reach=0.0, open=OPENING, seconds=0.8)
        self.views.append((raw(self.c.hand_image()), *self._hand_axes(), True))
        self._map_table()

    def _stow(self, status=None) -> None:
        """Fold the arm for driving. (Raised, it stood in front of the main camera, and the map got an
        obstacle right ahead of the robot wherever it went.)"""
        if self.c.arm()["lift"] > STOWED + 0.03 or status:
            self._arm(status, lift=STOWED, reach=0.0, seconds=1.0)

    def _map_table(self) -> None:
        w, h = self.target.size
        self.clutter = Clutter(self.target.p, float(w), float(h))
        for v in self.views[-8:]:
            self.clutter.add(*v)
        self._sides = {}
        if self.recorder.show:
            self.recorder.show(table=self.clutter.picture())

    def _side(self, at) -> float:
        """How many metres of detour it is worth not to stand at `at` (see Planner.standing_spot)."""
        if self.clutter is None:
            return 0.0
        dx, dz = at[0] - self.target.p[0], at[1] - self.target.p[1]
        away = math.hypot(dx, dz)
        if self.end_on is not None and abs(dx * self.end_on[0] + dz * self.end_on[1]) > 0.6 * away:
            return math.inf if self.strict else 3.0   # from here it is still too wide for the hand
        if away > 0.9:                                # farther off only the direction counts
            turn = round(math.degrees(math.atan2(dx, dz)) / 12)
            key, a = turn, math.radians(12 * turn)
            at = (self.target.p[0] + 0.7 * math.sin(a), self.target.p[1] + 0.7 * math.cos(a))
        else:
            key = round(at[0] / 0.05), round(at[1] / 0.05)
        if key not in self._sides:
            unseen = self.clutter.strip(at)[1]
            self._sides[key] = (math.inf if self.strict else 3.0) if self.clutter.in_the_way(at) else unseen
        return self._sides[key]

    # --- the job ---------------------------------------------------------------------------
    def grab(self, box) -> dict:
        """Pick up what is in `box` (see lock). Returns {"grasped": bool, "why": str}."""
        self.dbg["status"] = "locking on to the box"
        if not self.lock(box):
            return self._result(False, "could not pin down its position")
        if self.target.size[0] > OPENING + 0.02:      # too wide like this; maybe not seen from its end
            self.end_on = self.target.line[:2] / np.linalg.norm(self.target.line[:2])
            self.log(f"  {self.target.size[0] * 100:.0f} cm wide from here: going for one of its ends")
        self._look_at_table()
        self.dead: list = []                          # places walked to in search of a better side
        self.tried = []                               # standing places that did not work
        misses = blocked = 0
        closest = math.inf
        for side in range(self.SIDES):
            if not self._walk_up():
                break
            if not self._measure_again():
                self.log("  cannot make it out from here; trying another side")
                self.tried.append(self._here())
                continue
            # From close by the gripper camera sees best. Only clear evidence counts now: the arm can
            # feel for itself if it is blocked, but leaving a good place costs a walk round the table.
            self._look_at_table(close=True)
            if self.strict and self.clutter and self.clutter.in_the_way(self._here(), sure=0.07):
                self.log("  from here something stands in the arm's way; trying another side")
                blocked += 1
                self.tried.append(self._here())
                continue
            while misses < 3:
                if not self._get_within_reach():
                    closest = min(closest, self._away())
                    break
                if self.end_on is not None and self._side(self._here()) >= 3.0:
                    return self._result(False, "too wide for the gripper from the sides it can get to "
                                        f"(about {self.target.size[0] * 100:.0f} cm)")
                got = self._take()
                for aside in (0.022, -0.022):         # on its rim or handle? feel a little to either side
                    if got == "landed":
                        got = self._take(aside)
                if got == "held":
                    return self._result(True, f"picked up on attempt {misses + 1}")
                if got == "blocked":
                    blocked += 1
                    break
                misses += 1
                if got == "landed":
                    break
                self.log("  closed on nothing; measuring again")
                self._arm(lift=TOP, reach=0.0, open=OPENING, seconds=1.2)
                if not self._measure_again(pushed=0.05):               # it may have been nudged
                    break
            if misses >= 3:
                break
            self.tried.append(self._here())
        return self._result(False, f"missed it {misses} times" if misses else
                            "something is in the arm's way from every side it can stand" if blocked else
                            f"could not get closer than {closest:.2f} m from any side" if closest < math.inf
                            else "could not measure it up close")

    SIDES = 5                                         # how many standing places to try

    def _here(self):
        return self.sensor.pose_now()[:2]

    def _get_within_reach(self) -> bool:
        """Straight at it, then sideways along the counter's edge. Measures again after moving a lot."""
        away = self._away()
        self._turn_to_it()
        shift = away - float(np.clip(away, 0.42, REACH - 0.04))
        if abs(shift) > 0.01:
            moved = abs(self._creep(shift))
            if self._away() > REACH - 0.04:
                moved += self._slide_along()
            if self._away() > REACH - 0.02:
                self.log(f"  blocked {self._away():.2f} m from it")
                return False
            if moved > 0.12 and not self._measure_again():
                return False
            self._turn_to_it()
        return self._away() <= REACH - 0.02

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

    def _walk_up(self) -> bool:
        """Drive to a standing place within reach that has not been tried yet, measuring again on the
        way if the first look was from afar. False if there is none left to try."""
        self._stow("walking up")
        far, stalled, looked = self._away() > 2.2, 0, 0
        for _ in range(24):
            before = self.recorder.path_len
            goal = (float(self.target.p[0]), float(self.target.p[1]))
            self.dbg.update(status="walking up", goal=goal)
            res = self.follower.goto(goal, max_actions=20, log=False, arrive_m=0.40, avoid=self.tried,
                                     beside=(0.4, REACH - 0.06, 0.6), max_travel=0.5, spot_tol=0.1,
                                     side=self._side)
            moved = self.recorder.path_len - before
            if res["status"] == "no_path" and moved < 0.1:
                if self._away() < 0.95 and self._fresh_place() and self._side(self._here()) < math.inf:
                    break                             # as near as the map knows how; maybe near enough
                if looked < 4 and self._go_round():
                    looked += 1
                elif self.strict:                     # no clear side: try the least bad one
                    self.log("  no side looks clear; trying the best there is")
                    self.strict, self._sides = False, {}
                else:                                 # feel the way: straight on until it touches
                    self.log("  no way there on the map; creeping up to it")
                    return self._away() < 3.0 and self._fresh_place()
                continue
            self._turn_to_it(2.0)
            if far and self._away() < 1.9:
                far = False
                self._measure_again()
                self._stow("walking up")
            stalled = stalled + 1 if moved < 0.1 else 0
            if (res["status"] == "arrived" or stalled >= 2) and self._away() < 1.1 and self._fresh_place():
                break
            if stalled >= 2:
                return False
        self.log(f"  walked up: {self._away():.2f} m away")
        return True

    def _fresh_place(self) -> bool:
        return all(math.dist(self._here(), p) > 0.25 for p in self.tried)

    def _go_round(self) -> bool:
        """No good place on the floor seen so far. Choose the best side of the table all the same --
        clear for the arm, reachable as far as anyone knows -- and walk round to it, discovering the
        floor on the way. False if there is no such side (left)."""
        grid, planner, at = self.follower.grid, self.follower.planner, self.target.p[:2]
        walk, best = planner.distances(self._here()), None
        for deg in range(0, 360, 10):
            for away in (0.55, 0.7, REACH - 0.06):
                spot = (float(at[0] + away * math.sin(math.radians(deg))),
                        float(at[1] + away * math.cos(math.radians(deg))))
                col, row = grid.world_to_cell(*spot)
                if not (0 <= row < grid.n and 0 <= col < grid.n) or walk[row, col] > 25 \
                        or any(math.dist(spot, p) < 0.4 for p in self.tried + self.dead):
                    continue
                cost = walk[row, col] + 2.0 * self._side(spot)
                if cost < (best[0] if best else math.inf):
                    best = (cost, spot)
        if best is None:
            return False
        spot = best[1]
        self.log("  no good place on this side; going round to another one")
        self.dbg.update(status="going round to another side of it", goal=spot)
        before = self.recorder.path_len
        self._stow()
        self.follower.goto(spot, max_actions=60, log=False, arrive_m=0.25, floor=True)
        self.dead.append(spot)                        # been there (or as near as one gets)
        self._look_at_table()
        self._stow()
        for v in (-70, 140, -70):                     # what is the floor like here?
            self.recorder.step(self.c, "RotateRight" if v > 0 else "RotateLeft", degrees=abs(v))
            grid.update(self.sensor.read())
            grid.update(self.sensor.read())
        return self.recorder.path_len - before > 0.2 or len(self.dead) < 4

    def _take(self, aside: float = 0.0) -> str:
        """Reach over it, lower, close, lift. "held", "missed", or, if the arm's own encoders say that it
        did not get there, "blocked" (on the way out) or "landed" (came down on something). Closing the
        hand then would only knock things over. `aside`: aim this many metres to the right of it."""
        self._turn_to_it(0.1)
        if aside:
            self.recorder.step(self.c, "RotateRight" if aside > 0 else "RotateLeft",
                               degrees=math.degrees(abs(aside) / self._away()))
        height, away = float(self.target.p[2]), self._away()
        width = float(self.target.size[0]) if self.end_on is None else 0.03       # (unknown from its end)
        # No wider than needed: a wide open hand comes down on whatever stands next to it.
        wide = OPENING if self.end_on is not None else float(np.clip(width + SPARE, 0.05, OPENING))
        # Over the top and down -- but straight in at something tall, whose top the hand would hit.
        over = OVER if self.target.size[1] < 0.17 else 0.0
        self._arm("reaching over it" if over else "reaching straight in", lift=height + over, open=wide,
                  reach=0.0, seconds=1.2)
        at = self._arm(reach=away, seconds=1.5)
        if at["reach"] > away - 0.03:
            at = self._arm("lowering", lift=height, seconds=1.0)
        short, high = at["reach"] < away - 0.03, at["lift"] > height + 0.025
        if short or high:
            self.log(f"  something is in the arm's way (stopped at {at['reach']:.2f} of {away:.2f} m)" if short
                     else f"  the hand came down on something {100 * (at['lift'] - height):.0f} cm too high")
            self._arm("pulling the arm back", lift=min(height + 0.35, TOP), seconds=0.8)
            self._arm(reach=0.0, seconds=1.2)
            return "blocked" if short else "landed"
        self._arm("closing", open=0.0, seconds=0.8)
        self._arm("lifting", lift=height + OVER, seconds=1.2)
        gap = self._arm("pulling back", reach=0.25, seconds=1.5)["open"]
        self.log(f"  fingers stopped {gap * 100:.1f} cm apart")
        if gap < max(0.012, 0.4 * min(width, OPENING)):
            if gap > 0.012:                           # caught an edge of it, or something else: put it back
                self.log("  much thinner than what it should be: not a proper grip")
                self._arm("putting it back", reach=away, seconds=1.2)
                self._arm(lift=height, seconds=1.0)
            return "missed"
        if self._arm("holding it", seconds=1.0)["open"] < 0.5 * gap:
            self.log("  it slipped out of the fingers")
            return "missed"
        return "held"
