"""MuJoCo adapter for the Quest console. Owns its controller and renderer exclusively."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from robot import arm, stereo
from .quality import SIZE
from .manipulator import Manipulator
from .render import BatchCamera, QuestController
from .observer import Inspection, Observer


def depth_image(left, right, baseline):
    """Estimate depth from the head pair. Black means no reliable correspondence."""
    size = (256, 256)
    a, b = [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in (left, right)]
    forward, up = (0, 1, 0), (0, 0, 1)
    metres = stereo.depth(a, b, (np.zeros(3), forward, up), (np.array([baseline, 0, 0]), forward, up))
    valid = np.isfinite(metres)
    # Log scale keeps the first metre readable. TURBO runs from blue to red.
    t = np.log(np.clip(np.where(valid, metres, 4), 0.25, 4) / 0.25) / math.log(16)
    colour = cv2.applyColorMap((225 - 198 * t).astype(np.uint8), cv2.COLORMAP_TURBO)
    colour[~valid] = 0
    return cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)


class DepthPreview:
    """Keep up to one measurement in flight. Never build a backlog behind slow matching."""
    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth")
        self.last = self.pending = None
        self.due = 0.

    def needs_pair(self):
        if self.pending and self.pending.done():
            self.last, self.pending = self.pending.result(), None
        return self.pending is None and time.monotonic() >= self.due

    def update(self, pair, baseline):
        if pair is not None:
            self.due = time.monotonic() + .125
            if self.last is None:
                self.last = depth_image(*pair, baseline)
            else:
                self.pending = self.worker.submit(depth_image, *pair, baseline)
        return self.last


class Simulator:
    def __init__(self, scene, size=SIZE):
        self.robot = QuestController(scene, size, size)
        self.manipulator = Manipulator(self.robot)
        self.size, self.preview = size, DepthPreview()
        self.scene = scene
        self._cache = {}

    def advance(self, drive, turn, tilt, dt):
        """One bounded increment per accepted input. No latched velocity or queued motion."""
        c = self.robot
        if getattr(self, "manipulator", None) and not self.manipulator.folded() and (drive or turn):
            return True
        before = c.x, c.z, c.yaw, c.horizon
        c.yaw = (c.yaw + turn * 65 * dt) % 360
        c.horizon = min(60, max(-30, c.horizon + tilt * 45 * dt))
        blocked = False
        if drive:
            # At 0.4 m/s and <=100 ms this is shorter than the simulator's 5 cm collision step.
            d = drive * 0.4 * dt
            a = math.radians(c.yaw)
            try:
                c.place(c.x + d * math.sin(a), c.z + d * math.cos(a), c.yaw)
            except ValueError:
                blocked = True
        if before != (c.x, c.z, c.yaw, c.horizon):
            self._cache.clear()
        return blocked

    def observe(self, command, dt, entering):
        if entering:
            self.viewer = Observer(self.robot)
            self.inspection = Inspection(self.robot)
        self.viewer.update(self.robot, command, dt)
        self._cache.pop("god", None)
        if getattr(self, "manipulator", None) and not self.manipulator.folded():
            return "Arm extended · Patrol paused"
        if command["pause"] or not dt:
            return "Patrol paused" if command["pause"] else self.inspection.label
        if self.inspection.tick(self.robot, dt):
            self._cache.clear()
        return self.inspection.label

    def _shots(self, view):
        c = self.robot
        if view == "eyes":
            left, right = c.camera.rgb(*c._axes()), c.head_right_image()
            if right is None:
                raise RuntimeError("The head stereo pair is unavailable")
            return [left, right]
        if view == "god":
            return [c.camera.rgb_part(*pose, self.viewer.window) for pose in self.viewer.eyes]
        # Virtual stereo rigs. A narrow baseline limits excessive disparity close to the fingers.
        baseline = .064
        if view == "gripper":
            baseline = .018
            pos, forward, up = (c.to_world(v, n == 0)
                                for n, v in enumerate(arm.camera(c.real_arm()["q"])))
        elif view == "outside":
            pos, forward, up = c.outside_view()
        elif view == "overhead":
            pos, forward, up = [c.x, c.z, 2.15], [0, 0, -1], [0, 1, 0]
        else:
            raise ValueError("Unknown camera")
        right = np.cross(forward, up)
        offset = right * (baseline / (2 * np.linalg.norm(right)))
        return [c.camera.rgb(np.asarray(pos) + delta, forward, up) for delta in (-offset, offset)]

    def capture(self, view, depth, telemetry):
        c, cache = self.robot, self._cache
        if not cache:
            c._show()
        measure = depth and self.preview.needs_pair() and "measured" not in cache
        pair = None
        if view not in cache or measure:
            if isinstance(c.camera, BatchCamera):
                # Reuse the simulator's calibrated transforms while collecting one multi-view job.
                c.camera.collecting = True
                try:
                    shots = self._shots(view)
                    mode = None
                    if measure:
                        mode = "main" if view == "eyes" else "extra"
                        if mode == "extra":
                            shots += self._shots("eyes")
                finally:
                    c.camera.collecting = False
                cache[view], pair = c.camera.batch(shots, mode)
            else:
                cache[view] = self._shots(view)
                if measure:
                    pair = cache[view] if view == "eyes" else self._shots("eyes")
        images = list(cache[view])
        if depth:
            if pair is not None:
                cache["measured"] = True
            images.append(self.preview.update(pair, c.HEAD_PAIR))
        data = {}
        if telemetry:
            arm = c.arm()
            data = dict(x=c.x, z=c.z, yaw=c.yaw, pitch=c.horizon,
                        lift=float(arm["q"][0]), gap=arm["open"] * 1000)
        return images, data

    def close(self):
        self.preview.worker.shutdown()
        self.robot.stop()
