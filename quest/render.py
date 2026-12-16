"""The headset's own renderer: both eyes at once, with marks drawn in, as JPEGs.

A separate process, because the graphics library can't share one. It shows what the app's robot is doing
(quest/headset.py sets its state); nothing rendered here reaches the robot or GPT.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from robot.mujoco_render import SceneCamera, _Filament, _device_name
from robot.mujoco_sim import MujocoController

# Pixels per eye, JPEG quality, how many lamps cast shadows (the sun is the first; without its shadow it would shine
# through the walls, so then it is off), reflections. Measured on the laptop: shadows cost most by far, pixels next to
# nothing.
PROFILES = {"smooth": (1024, 90, 0, False), "balanced": (1152, 92, 2, False), "sharp": (1536, 95, 9, True)}


def jpeg(rgb, quality) -> bytes:
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


def draw(pic, pos, fwd, up, window, marks) -> None:
    """Marks at places in the room, seen from this eye. `marks`: ("dot" | "ring", place, colour, radius in metres),
    ("line", places, colour) or ("text", place, colour, words)."""
    n, (x0, y0, x1, y1) = pic.shape[0], window
    R = np.stack([np.cross(fwd, up), -np.asarray(up), fwd])
    per = n / (x1 - x0) / 2                           # pixels per unit of x / z (90 degrees fill the window 0..1)

    def spot(q):
        return (int(round((0.5 - x0) / (x1 - x0) * n + per * q[0] / q[2])),
                int(round((0.5 - y0) / (y1 - y0) * n + per * q[1] / q[2])))
    for kind, place, colour, *more in marks:
        q = (np.atleast_2d(place) - pos) @ R.T
        if kind == "line":
            for a, b in zip(q, q[1:]):
                if max(a[2], b[2]) < 0.1:
                    continue
                if min(a[2], b[2]) < 0.1:             # (cut off what is behind the eye)
                    cut = a + (b - a) * (0.1 - a[2]) / (b[2] - a[2])
                    a, b = (cut, b) if a[2] < 0.1 else (a, cut)
                if max(abs(v) for p in (a, b) for v in spot(p)) < 20000:
                    cv2.line(pic, spot(a), spot(b), colour, max(2, n // 400), cv2.LINE_AA)
            continue
        q = q[0]
        if q[2] < 0.15 or max(abs(q[0]), abs(q[1])) > 4 * q[2]:
            continue
        at = spot(q)
        if kind == "text":
            size = n / 1152
            (w, _), _ = cv2.getTextSize(more[0], cv2.FONT_HERSHEY_DUPLEX, 0.8 * size, 1)
            at = at[0] - w // 2, at[1]
            for c, thick in (((15, 25, 35), 5), (colour, 1)):
                cv2.putText(pic, more[0], at, cv2.FONT_HERSHEY_DUPLEX, 0.8 * size, c, max(1, round(thick * size)), cv2.LINE_AA)
        else:
            r = max(3, int(per * more[0] / q[2]))
            cv2.circle(pic, at, r, colour, -1 if kind == "dot" else max(2, n // 300), cv2.LINE_AA)


class _Eyes(_Filament):
    def __init__(self, xml, size, fov, profile) -> None:
        _, self._quality, self._shadows, self._reflections = PROFILES[profile]
        super().__init__(xml, size, size, fov)
        self._targets, self._pool = {}, ThreadPoolExecutor(max_workers=2)

    def _lights(self, spec):
        if self._shadows < 9:
            for n in spec.numerics:
                if n.name == "filament.shadows.map_size":
                    n.data = [1024.0]
            for t in spec.texts:
                if t.name == "filament.shadows.type":
                    t.data = "pcf"
        casting = sorted((i for i in spec.lights if i.castshadow), key=lambda i: -i.intensity)
        for light in casting[self._shadows:]:
            light.castshadow = False
            if light.name == "sun":
                light.intensity = 0.0
        return spec

    def batch(self, shots, pair, marks):
        """`shots` = [(position, forward, up, window)]. `pair`: the last two are the head's stereo pair ("extra": only
        for the depth picture). Returns ([jpeg], pair of small pictures or None), or None if the pictures are black."""
        jobs, pics = [], []
        for i, (pos, fwd, up, window) in enumerate(shots):
            extra = pair == "extra" and i >= len(shots) - 2
            name = ("small" if extra else "eye") + str(i)
            if name not in self._targets:
                self._targets[name] = np.empty((256, 256, 3), np.uint8) if extra else np.empty_like(self._rgb)
                self._r.target(name, self._targets[name])
            pic = self._targets[name]
            self._render(name, pos, fwd, up, window, shadows=self._shadows > 0, reflections=self._reflections)
            pics.append(pic)
            if not extra:                             # packed while the graphics chip draws the next one
                def pack(pic=pic, view=(pos, fwd, up, window)):
                    draw(pic, *view, marks)
                    return jpeg(pic, self._quality)
                jobs.append(self._pool.submit(pack))
        if any(p.max() < 8 for p in pics):
            return None
        done = [job.result() for job in jobs]
        return done, [cv2.resize(p, (256, 256), interpolation=cv2.INTER_AREA) for p in pics[-2:]] if pair else None


def _worker(pipe, xml, size, fov, profile) -> None:
    try:
        if os.path.exists("/dev/dxg"):
            os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # (the graphics library is chatty; real trouble comes back below)
        name = _device_name()
        cam = _Eyes(str(xml), size, fov, profile)
        cam.rgb([0, 0, 1.5], [0, 1, 0], [0, 0, 1])
        pipe.send(name)
        while True:
            method, *args = pipe.recv()
            pipe.send(getattr(cam, method)(*args))
    except EOFError:
        pass
    except Exception:
        pipe.send(RuntimeError(traceback.format_exc()))
    finally:
        os._exit(0)                                   # the graphics library crashes when it is taken down


class EyesCamera(SceneCamera):
    """`SceneCamera`, plus `batch`. While `collecting`, taking a picture only returns where from."""
    collecting = False

    def __init__(self, size, fov, profile) -> None:
        super().__init__(size, size, fov)
        self.profile = profile

    def load(self, xml) -> None:
        self.close()
        self._xml, self._state = xml, None
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, xml, self._size[0], self._size[2], self.profile), daemon=True)
        self._proc.start()
        child.close()
        self.gpu = self._receive()

    def _receive(self):
        reply = self.pipe.recv()
        if isinstance(reply, Exception):
            self.close()
            raise reply
        return reply

    def _ask(self, msg):
        self.pipe.send(msg)
        return self._receive()

    def close(self) -> None:
        if self._proc is not None:
            self.pipe.close()
            self._proc.kill()
            self._proc.join()
            self._proc = None

    def rgb(self, pos, forward, up):
        return (pos, forward, up, (0, 0, 1, 1)) if self.collecting else super().rgb(pos, forward, up)

    def rgb_part(self, pos, forward, up, window):
        return (pos, forward, up, window) if self.collecting else super().rgb_part(pos, forward, up, window)

    def batch(self, shots, pair=None, marks=()):
        msg = ("batch", shots, pair, marks)
        got = self._ask(msg)
        if got is None:                               # (see SceneCamera._lit)
            state = self._state
            self.load(self._xml)
            if state is not None:
                self.set_state(*state)
            got = self._ask(msg)
            if got is None:
                raise RuntimeError("the headset's pictures stay black")
        return got


class Mirror(MujocoController):
    """A second copy of the room, only to look at: it is put where the real one is."""

    def __init__(self, scene, profile) -> None:
        self.profile = profile
        size = PROFILES[profile][0]
        super().__init__(scene, size, size)

    def reset(self, *args, **kwargs):
        if not isinstance(self.camera, EyesCamera):   # (the parent's constructor gets here before it loads anything)
            self.camera = EyesCamera(self.camera._size[0], self.camera._size[2], self.profile)
        return super().reset(*args, **kwargs)
