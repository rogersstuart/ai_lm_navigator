"""The headset's own renderer: both eyes at once, with marks drawn in, as one H.264 picture (or two JPEGs).

A separate process, because the graphics library can't share one. It shows what the app's robot is doing
(quest/headset.py sets its state); nothing rendered here reaches the robot or GPT.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import cv2
import numpy as np

from robot.mujoco_render import SceneCamera, _Filament, _device_name
from robot.mujoco_sim import MujocoController

# Pixels per eye, JPEG quality (only for an old headset app), how many lamps cast shadows (the sun is the first; without its shadow it would shine
# through the walls, so then it is off), reflections, H.264 quality (less = better). Measured on the laptop: shadows cost most by far, pixels next to
# nothing.
PROFILES = {"smooth": (1536, 90, 0, False, 21), "balanced": (1536, 92, 2, False, 21), "sharp": (2048, 92, 9, True, 20)}


def jpeg(rgb, quality) -> bytes:
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


class Film:
    """Both eyes side by side as H.264, every picture on its way at once (none held back). On the processor: the laptop's
    own H.265 encoder makes a little better pictures, but keeps 5-7 of them back, a third of a second (2026-12-16)."""

    def __init__(self, size, quality) -> None:
        import av
        self._av, self._n = av, 0
        c = self._c = av.CodecContext.create("libx264", "w")
        c.width, c.height, c.pix_fmt, c.time_base = 2 * size, size, "yuv420p", Fraction(1, 60)
        c.options = {"preset": "superfast", "tune": "zerolatency", "crf": str(quality), "maxrate": "60M", "bufsize": "12M",
                     "g": "100000", "forced-idr": "1", "threads": "6",
                     "x264-params": "colorprim=smpte170m:transfer=bt709:colormatrix=smpte170m"}
        c.open()

    def add(self, left, right, whole) -> bytes:
        """`whole`: a picture that needs none before it (the headset has just connected, or lost one)."""
        yuv = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_RGB2YUV_I420)
        f = self._av.VideoFrame.from_ndarray(yuv, format="yuv420p")
        f.pts = self._n
        f.pict_type = self._av.video.frame.PictureType.I if whole or not self._n else self._av.video.frame.PictureType.NONE
        self._n += 1
        return b"".join(bytes(p) for p in self._c.encode(f))


def small_of(pic, size) -> bytes:
    """The middle of it, for the app's window (which has another shape)."""
    n, (w, h) = pic.shape[0], size
    cut = round(n * (1 - h / w) / 2)
    return jpeg(cv2.resize(pic[cut:n - cut], (w, h), interpolation=cv2.INTER_AREA), 92)


def draw(pic, pos, fwd, up, window, marks) -> None:
    """Marks at places in the room, seen from this eye. `marks`: ("dot" | "ring" | "hint" (a thin ring), place, colour, radius in metres),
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
            cv2.circle(pic, at, r, colour, {"dot": -1, "hint": 1}.get(kind, max(2, n // 300)), cv2.LINE_AA)


class _Xray:
    """What the robot believes (gui/belief.py), drawn by a second graphics engine of its own, so that it can be laid over the
    room see-through: this binding of Filament draws only one scene per engine. One mesh of fixed size, filled anew."""

    DARK = 0.3                                        # how bright the room stays behind it

    def __init__(self) -> None:
        import mujoco
        from mujoco import mjrf as rf
        from mujoco.rendering.filament.model_scene import ModelScene
        from mujoco.rendering.filament.renderer import Renderer
        from gui.belief import MOST, texture
        self.rf, ctx = rf, rf.Context(rf.ContextConfig(graphics_api=rf.GraphicsApi.GRAPHICS_API_OPENGL))
        self.r = Renderer(ctx)
        empty = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><light pos='0 0 4' dir='0.3 0.2 -1' directional='true'/></worldbody></mujoco>")
        self._keep = [empty, ModelScene(ctx, empty, self.r.scene("xray"))]
        self._keep[1].update(mujoco.MjData(empty))
        pic = texture()
        self.colours = ctx.create_texture(rf.TextureConfig(width=pic.shape[1], height=pic.shape[0],
                                                           format=rf.PixelFormat.PIXEL_FORMAT_RGBA8,
                                                           color_space=rf.ColorSpace.COLORSPACE_SRGB,
                                                           sampler_type=rf.SamplerType.TEXTURE_2D))
        data = rf.TextureData()
        data.set_image(pic.tobytes())
        self.colours.upload(data)
        A, U, T = rf.VertexAttribute, rf.VertexAttributeUsage, rf.VertexAttributeType
        self.most = MOST
        self.config = rf.MeshConfig(
            max_vertices=MOST, max_indices=3 * 2 * MOST, interleaved=False, index_type=rf.IndexType.INDEX_TYPE_U32,
            primitive_type=rf.MeshPrimitiveType.MESH_PRIMITIVE_TYPE_TRIANGLES,
            attributes=[A(usage=U.VERTEX_ATTRIBUTE_USAGE_POSITION, type=T.VERTEX_ATTRIBUTE_TYPE_FLOAT3),
                        A(usage=U.VERTEX_ATTRIBUTE_USAGE_NORMAL, type=T.VERTEX_ATTRIBUTE_TYPE_FLOAT3),
                        A(usage=U.VERTEX_ATTRIBUTE_USAGE_UV, type=T.VERTEX_ATTRIBUTE_TYPE_FLOAT2)])
        self.mesh = ctx.create_mesh(self.config)
        self.thing = ctx.create_renderable(rf.RenderableParams(cast_shadow=False, receive_shadow=False))
        self.version, self.shown, self.targets = None, False, {}

    def load(self, version, model) -> None:
        """A new model: {places, normals, uv, triangles} (or None: nothing yet)."""
        self.version = version
        n = 0 if model is None else len(model["triangles"])
        if model is not None and (len(model["places"]) > self.most or n > self.config.max_indices):
            n = 0                                     # (too big: gui/belief.py keeps it smaller than this)
        if n:
            more = self.most - len(model["places"])

            def filled(a, k):
                return np.concatenate([a.astype(np.float32), np.zeros((more, k), np.float32)]).tobytes()
            data = self.rf.MeshData(compute_bounds=True)
            data.set_vertices(self.config, filled(model["places"], 3) + filled(model["normals"], 3) + filled(model["uv"], 2))
            data.set_indices(self.config, np.concatenate(
                [model["triangles"], np.zeros(self.config.max_indices - n, np.uint32)]).tobytes())
            self.mesh.upload(data)
            self.thing.set_mesh(self.mesh, 0, n)
            looks = self.thing.get_material()
            looks.color_texture, looks.emissive = self.colours, 0.45
            self.thing.set_material(looks)
        if bool(n) != self.shown:
            (self.r.scene("xray").add_renderable if n else self.r.scene("xray").remove_renderable)(self.thing)
            self.shown = bool(n)

    def draw(self, name, size, camera):
        """Into a picture of its own: black where there is nothing."""
        if name not in self.targets:
            self.targets[name] = np.zeros((size, size, 3), np.uint8)
            self.r.target(name, self.targets[name])
        from mujoco.rendering.filament.renderer import View
        self.r.render([View(scene="xray", target=name, camera=camera, shadows=False, skybox=False, reflections=False,
                            haze=False, headlight=True, headlight_intensity=30000.0)])
        return self.targets[name]

    @classmethod
    def over(cls, room, xray) -> None:
        """Lay it over the room (in place): the room dimmed, the model see-through to all of it."""
        cv2.convertScaleAbs(room, room, cls.DARK)
        cv2.copyTo(xray, (xray.max(2) > 14).view(np.uint8), room)   # (the engine's dithering leaves the black a little grey)


class _Eyes(_Filament):
    def __init__(self, xml, size, fov, profile) -> None:
        _, self._quality, self._shadows, self._reflections, self._crf = PROFILES[profile]
        super().__init__(xml, size, size, fov)
        self._targets, self._pool, self._film = {}, ThreadPoolExecutor(max_workers=2), None
        self._packing = ThreadPoolExecutor(max_workers=1)                # (one after the other: each needs the one before)
        self.done = None                              # where finished pictures go: fn(job, result)
        self._xray = None                             # what the robot believes (button B): a _Xray, once asked for

    def xray(self, version, model) -> None:
        if self._xray is None:
            self._xray = _Xray()
        self._xray.load(version, model)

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

    def start(self, job, shots, pair, marks, film=None, also=None, xray=False):
        """Draw now; pack (mark, encode) while the next one is drawn. The packed result goes to `self.done(job, ...)`.
        Returns the pair of small pictures for the depth picture (or None), or "black" if the pictures are black.
        `xray`: lay what the robot believes over it (loaded before by `xray`)."""
        pics, small = [], None
        for i, (pos, fwd, up, window) in enumerate(shots):
            extra = pair == "extra" and i >= len(shots) - 2
            name = ("small" if extra else "eye") + str(i)
            if name not in self._targets:
                self._targets[name] = np.empty((256, 256, 3), np.uint8) if extra else np.empty_like(self._rgb)
                self._r.target(name, self._targets[name])
            self._render(name, pos, fwd, up, window, shadows=self._shadows > 0, reflections=self._reflections)
            pics.append(self._targets[name])
        if any(p.max() < 8 for p in pics):
            return "black"
        if pair:
            small = [cv2.resize(p, (256, 256), interpolation=cv2.INTER_AREA) for p in pics[-2:]]
        eyes = [(p.copy(), view[:4]) for p, view in zip(pics, shots) if p.shape[0] == self._rgb.shape[0]][:2]
        over = []
        if xray and self._xray is not None:
            size = self._rgb.shape[0]
            over = [self._xray.draw(f"x{i}", size, self._camera(*view)).copy() for i, (_, view) in enumerate(eyes)]

        def pack():
            try:
                for (pic, _), x in zip(eyes, over):
                    _Xray.over(pic, x)
                list(self._pool.map(lambda e: draw(e[0], *e[1], marks), eyes))       # (both eyes at once)
                shown = self._pool.submit(small_of, eyes[0][0], also) if also else None
                if film:
                    if self._film is None:
                        self._film = Film(eyes[0][0].shape[0], self._crf)
                    done = [self._film.add(eyes[0][0], eyes[1][0], film == "whole")]
                else:
                    done = list(self._pool.map(lambda e: jpeg(e[0], self._quality), eyes))
                self.done(job, (done, shown.result() if shown else None))
            except Exception:
                self.done(job, RuntimeError(traceback.format_exc()))
        self._packing.submit(pack)
        return small

    def batch(self, shots, pair, marks, film=None, also=None):
        """`shots` = [(position, forward, up, window)]. `pair`: the last two are the head's stereo pair ("extra": only
        for the depth picture). `film`: as H.264 ("next", or "whole" for a picture that stands alone) instead of JPEGs.
        `also`: the left eye once more as a JPEG of this (width, height). Returns ([packed pictures], pair of small pictures
        or None, that JPEG or None), or None if the pictures are black."""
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
                    return None if film else jpeg(pic, self._quality)
                jobs.append(self._pool.submit(pack))
        if any(p.max() < 8 for p in pics):
            return None
        done = [job.result() for job in jobs]
        shown = self._pool.submit(small_of, pics[0], also) if also else None
        if film:
            if self._film is None:
                self._film = Film(pics[0].shape[0], self._crf)
            done = [self._film.add(pics[0], pics[1], film == "whole")]
        return done, [cv2.resize(p, (256, 256), interpolation=cv2.INTER_AREA) for p in pics[-2:]] if pair else None, \
            shown.result() if shown else None


def _worker(pipe, xml, size, fov, profile, results=None) -> None:
    try:
        if os.path.exists("/dev/dxg"):
            os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # (the graphics library is chatty; real trouble comes back below)
        name = _device_name()
        cam = _Eyes(str(xml), size, fov, profile)
        cam.rgb([0, 0, 1.5], [0, 1, 0], [0, 0, 1])
        if results is not None:
            lock = threading.Lock()

            def done(job, result):
                with lock:
                    results.send((job, result))
            cam.done = done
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
    """`SceneCamera`, plus `batch`, and `start` + `finish`: the next picture is drawn while the last one is packed. While
    `collecting`, taking a picture only returns where from."""
    collecting = False

    def __init__(self, size, fov, profile) -> None:
        super().__init__(size, size, fov)
        self.profile = profile
        self._jobs, self._finished, self._got = 0, {}, threading.Condition()

    def load(self, xml) -> None:
        self.close()
        self._xml, self._state, self._xray = xml, None, None
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self._results, results = ctx.Pipe(duplex=False)
        self._proc = ctx.Process(target=_worker, args=(child, xml, self._size[0], self._size[2], self.profile, results),
                                 daemon=True)
        self._proc.start()
        child.close()
        results.close()
        threading.Thread(target=self._collect, args=(self._results,), daemon=True, name="headset pictures").start()
        self.gpu = self._receive()

    def _collect(self, results) -> None:
        try:
            while True:
                job, result = results.recv()
                with self._got:
                    self._finished[job] = result
                    self._got.notify_all()
        except (EOFError, OSError):
            with self._got:
                self._finished[None] = RuntimeError("the headset's renderer has gone")
                self._got.notify_all()

    def start(self, shots, pair=None, marks=(), film=None, also=None, xray=None):
        """Draw at once; returns (ticket for finish, pair of small pictures or None). `xray`: what the robot believes, laid
        over it (gui/belief.py: Belief.scene(), or False for nothing; None: off)."""
        self._jobs += 1
        if xray is not None:
            version, model = xray or (0, None)
            if version != self._xray:                 # (only when it has changed: it can be some megabytes)
                self._ask(("xray", version, model))
                self._xray = version
        small = self._ask(("start", self._jobs, shots, pair, marks, film, also, xray is not None))
        if isinstance(small, str):                    # black (see SceneCamera._lit)
            state = self._state
            self.load(self._xml)
            if state is not None:
                self.set_state(*state)
            small = self._ask(("start", self._jobs, shots, pair, marks, film and "whole", also, False))
            if isinstance(small, str):
                raise RuntimeError("the headset's pictures stay black")
        return self._jobs, small

    def finish(self, job, timeout=10.0):
        """([packed pictures], window's JPEG or None) of a picture `start`ed before."""
        with self._got:
            if not self._got.wait_for(lambda: job in self._finished or None in self._finished, timeout):
                raise RuntimeError("the headset's picture did not come")
            result = self._finished.pop(job, None) or self._finished[None]
        if isinstance(result, Exception):
            raise result
        return result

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

    def batch(self, shots, pair=None, marks=(), film=None, window=None):
        msg = ("batch", shots, pair, marks, film, window)
        got = self._ask(msg)
        if got is None:                               # (see SceneCamera._lit)
            state = self._state
            self.load(self._xml)
            if state is not None:
                self.set_state(*state)
            got = self._ask((*msg[:4], film and "whole", window))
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
