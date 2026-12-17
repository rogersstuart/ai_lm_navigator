"""Realistic lighting + GPU rendering for the MuJoCo kitchens (Filament, physically based).

The converted iTHOR scenes ship with ONE harsh directional light, no surface properties, and black
nothing outside the windows. `relight` fixes the scene before it is compiled: a daylight sky, sun
through the windows, ceiling lamps, ambient light from the sky, and metal/glass/wood/ceramic surface
properties inferred from material names.

`SceneCamera` renders in a separate process, one per kitchen: Filament crashes when its context is
destroyed or a second scene is loaded, and this way that can neither break nor kill the robot.

GPU: on WSL, Mesa's `d3d12` driver reaches the Windows GPU (verified on an Adreno X1-85). The
renderer picks it automatically when /dev/dxg exists, unless GALLIUM_DRIVER is already set.
"""

from __future__ import annotations

import io
import math
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

from robot.arm import add_arm

AMBIENT, LAMP, SUN = 30000.0, 600000.0, 500000.0   # filament camera is exposed for daylight
VISUAL_GROUP = 0                                     # the converter puts visible meshes in group 0

# (name fragments, metallic, roughness) -- first match wins; names come from the THOR materials.
_SURFACES = [
    (("decal", "readout", "screen"), 0.0, 0.5),
    (("glass", "window"), 0.0, 0.05),
    (("mirror",), 1.0, 0.02),
    (("chrome",), 1.0, 0.12),
    (("brushed", "hammered", "metal", "aluminum", "iron", "brass", "steel"), 0.9, 0.35),
    (("fridge_primary", "microwave_primary", "toaster_primary", "coffee_machine"), 0.1, 0.3),
    (("porcelain", "plate", "mug", "cup", "bowl", "ceramic", "sink"), 0.0, 0.18),
    (("granite", "marble", "countertop"), 0.0, 0.25),
    (("wood",), 0.0, 0.5),
    (("plastic", "soap", "light_switch"), 0.0, 0.4),
    (("apple", "tomato"), 0.0, 0.3),
    (("wall", "drywall", "ceiling", "paper", "mat", "fabric", "carpet"), 0.0, 0.9),
]

# Filament quality settings, read by MuJoCo from the model's custom fields.
# No "ssct" (soft shadows guessed from what is in the picture): patches on plain walls changed with every step of the
# camera. Moved by 2 mm, 11% of the picture visibly changed; without it 0.04%.
_NUMERIC = {"filament.ao.ssct": 0, "filament.ao.radius": 0.6, "filament.ao.bent_normals": 1,
            # No glow (bloom): on this graphics chip it now and then spoiled a picture, a white-red glare or dark
            # circles over all of it (6 of 400 in one of three runs), and the robot works from these pictures.
            "filament.bloom.enabled": 0,
            "filament.shadows.map_size": 2048, "filament.haze.enabled": 0}
_TEXT = {"filament.shadows.type": "soft", "filament.ao.type": "ground_truth",
         "filament.ao.quality": "high", "filament.ao.upsampling": "high",
         "filament.cg.tone_mapping": "aces"}


def _surface(name: str):
    n = name.lower()
    for keys, metallic, roughness in _SURFACES:
        if any(k in n for k in keys):
            return metallic, roughness
    return 0.0, 0.6


def _windows(m, d):
    """[(centre, inward unit normal)] of the window panes."""
    import mujoco
    out, centre = [], _room_centre(m, d)
    for g in range(m.ngeom):
        mat = m.geom_matid[g]
        if m.geom_group[g] != VISUAL_GROUP or mat < 0 or m.mat_rgba[mat][3] > 0.35:
            continue
        half = m.geom_aabb[g][3:]
        if np.sort(half)[1] < 0.25:                  # panes are big in two directions
            continue
        axis = np.zeros(3)
        axis[int(np.argmin(half))] = 1.0
        R = d.geom_xmat[g].reshape(3, 3)
        pos = d.geom_xpos[g] + R @ m.geom_aabb[g][:3]
        n = R @ axis
        if abs(n[2]) > 0.5:                          # a glass table top is not a window
            continue
        n = n if n @ (centre - pos) > 0 else -n
        out.append((pos, n / np.linalg.norm(n)))
    return out


def _room_centre(m, d):
    for b in range(m.nbody):
        if m.body(b).name.lower().startswith("floor"):
            pts = [d.geom_xpos[g] for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]]
                   == m.body_weldid[b] and m.geom_bodyid[g] >= b and m.geom_bodyid[g] <= b + 2]
            if pts:
                return np.mean(pts, axis=0) + [0, 0, 1.2]
    return np.asarray(m.stat.center)


def _lamp_spots(m, d, spacing=2.4):
    """Ceiling lamp positions: a grid over the floor, kept where there is floor and a ceiling."""
    import mujoco
    group = np.array([g == VISUAL_GROUP for g in range(6)], dtype=np.uint8)
    gid = np.zeros(1, np.int32)
    c, e = m.stat.center, m.stat.extent
    spots = []
    for x in np.arange(c[0] - e / 2, c[0] + e / 2, spacing):
        for y in np.arange(c[1] - e / 2, c[1] + e / 2, spacing):
            p = np.array([x, y, 2.0])
            up = mujoco.mj_ray(m, d, p, np.array([0, 0, 1.0]), group, 1, -1, gid)
            down = mujoco.mj_ray(m, d, p, np.array([0, 0, -1.0]), group, 1, -1, gid)
            if 0.2 < up < 3.0 and 0.9 < down < 2.2:
                spots.append((x, y, 2.0 + up - 0.35))
    return spots[:9]


def _sky(size=64):
    """Cube-map faces (size*6, size, 3) of a soft daytime sky over pale ground, +Z up."""
    faces = []
    v, u = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
    # right, left, up, down, front, back (MuJoCo skyboxes are Y-up cube maps)
    for k in range(6):
        if k == 2:
            h = 1 / np.sqrt(1 + u * u + v * v)
        elif k == 3:
            h = -1 / np.sqrt(1 + u * u + v * v)
        else:
            h = -v / np.sqrt(1 + u * u + v * v)
        t = np.clip(h, 0, 1)[..., None] ** 0.5
        sky = np.array([225, 236, 248.]) * (1 - t) + np.array([120, 170, 230.]) * t
        ground = np.array([150, 150, 138.])
        w = np.clip(h * 8 + 0.5, 0, 1)[..., None]
        faces.append(sky * w + ground * (1 - w))
    return np.concatenate(faces).astype(np.uint8)


# Objects the original rooms hide (this mug is down in the sink, behind a cooking pot): put them where
# a person would expect to see them. {room: {object: the thing to stand it next to}}
PLACE_BESIDE = {"FloorPlan10": {"Mug": "CoffeeMachine"}}
_BODY = {"Mug": "mug_", "CoffeeMachine": "coffeemaker_"}        # body-name prefixes in the scene files


def _level(spec) -> None:
    """Put the floor at height 0 (FloorPlan3's is 22 cm up, so the robot found no floor there)."""
    import mujoco
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    group = np.array([k == VISUAL_GROUP for k in range(6)], np.uint8)
    hit, c, r = np.zeros(1, np.int32), m.stat.center, m.stat.extent
    z = [1.9 - mujoco.mj_ray(m, d, np.array([x, y, 1.9]), np.array([0, 0, -1.0]), group, 1, -1, hit)
         for x in np.arange(c[0] - r, c[0] + r, 0.3) for y in np.arange(c[1] - r, c[1] + r, 0.3)]
    z = [h for h in z if abs(h) < 0.5]
    floor = float(np.median(z)) if z else 0.0
    if abs(floor) > 0.03:
        for thing in [*spec.worldbody.bodies, *spec.worldbody.geoms]:
            thing.pos = np.asarray(thing.pos) - [0, 0, floor]


def arrange(spec, room: str) -> None:
    """Level the floor and apply PLACE_BESIDE to an MjSpec, in place: stand the object on the same
    surface as its neighbour, clear of everything else. Both the renderer and the simulator must call
    this."""
    import mujoco
    _level(spec)
    todo = PLACE_BESIDE.get(room, {})
    if not todo:
        return
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def find(kind):
        """(body id, lowest corner, highest corner) from the real mesh points."""
        b = next(b for b in range(m.nbody) if m.body_parentid[b] == 0
                 and m.body(b).name.startswith(_BODY[kind]))
        pts = []
        for g in np.flatnonzero((m.geom_group == VISUAL_GROUP) & (m.body_rootid[m.geom_bodyid] == b)):
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        pts = np.concatenate(pts)
        return b, pts.min(0), pts.max(0)

    group = np.array([k == VISUAL_GROUP for k in range(6)], np.uint8)
    hit = np.zeros(1, np.int32)
    for thing, neighbour in todo.items():
        b, lo, hi = find(thing)
        _, nlo, nhi = find(neighbour)
        r = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 0.03
        footprint = [(u, v) for u in np.linspace(-r, r, 7) for v in np.linspace(-r, r, 7)]

        def surface(x, y):
            """Height of the first thing below (x, y), seen from above the neighbour."""
            top = nhi[2] + 0.1
            return top - mujoco.mj_ray(m, d, np.array([x, y, top]), np.array([0, 0, -1.0]),
                                       group, 1, b, hit)

        best = None
        for dist in np.arange(0.1, 0.8, 0.03):       # nearest clear, flat patch of the same surface
            for a in np.arange(0, 2 * math.pi, math.pi / 12):
                x = (nlo[0] + nhi[0]) / 2 + dist * math.cos(a)
                y = (nlo[1] + nhi[1]) / 2 + dist * math.sin(a)
                z = surface(x, y)
                if abs(z - nlo[2]) < 0.03 and all(abs(surface(x + u, y + v) - z) < 0.006
                                                  for u, v in footprint):
                    best = (x, y, z)
                    break
            if best:
                break
        if best is None:
            raise RuntimeError(f"{room}: no room for the {thing} beside the {neighbour}")
        shift = np.array(best) - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
        spec.body(m.body(b).name).pos = m.body_pos[b] + shift


def relight(spec):
    """Edit an MjSpec in place: sky, sun, lamps, ambient light, surface properties, quality."""
    import mujoco
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for light in list(spec.lights):
        spec.delete(light)
    for mat in spec.materials:
        mat.metallic, mat.roughness = _surface(mat.name)
    for k, v in _NUMERIC.items():
        spec.add_numeric(name=k, data=[float(v)], size=1)
    for k, v in _TEXT.items():
        spec.add_text(name=k, data=v)
    spec.visual.quality.offsamples = 4

    sky = _sky()
    # Indoors, ambient light is mostly daylight bounced off walls and floor: the same gradient, but
    # nearly neutral, or the whole room turns blue.
    grey = sky.mean(axis=2, keepdims=True)
    bounce = np.clip((0.25 * sky + 0.75 * grey) * [1.04, 1.0, 0.95], 0, 255).astype(np.uint8)
    for name, kind, sky in (("sky", mujoco.mjtTexture.mjTEXTURE_SKYBOX, sky),
                            ("sky_light", mujoco.mjtTexture.mjTEXTURE_CUBE, bounce)):
        tex = spec.add_texture(name=name, type=kind, width=sky.shape[1], height=sky.shape[0],
                               nchannel=3, colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB)
        tex.data = sky.tobytes()
    T = mujoco.mjtLightType
    # Lamps are spots, not points: a shadowed point light costs 6 shadow maps, and beyond ~24 maps
    # Filament silently drops EVERY light.
    spec.worldbody.add_light(name="ambient", type=T.mjLIGHT_IMAGE, texture="sky_light",
                             intensity=AMBIENT, castshadow=False)
    for i, (x, y, z) in enumerate(_lamp_spots(m, d)):
        spec.worldbody.add_light(name=f"lamp{i}", type=T.mjLIGHT_SPOT, pos=[x, y, z], dir=[0, 0, -1],
                                 cutoff=86, softness=0.5, intensity=LAMP, range=9, bulbradius=0.12,
                                 diffuse=[1.0, 0.93, 0.82], castshadow=True)
    win = _windows(m, d)
    if win:                                          # sun comes in through the windows, at an angle
        n = np.sum([w[1] for w in win], axis=0)
        n = n if np.linalg.norm(n) > 1e-3 else win[0][1]
        n = n / np.linalg.norm(n)
        a = math.radians(25)
        az = np.array([n[0] * math.cos(a) - n[1] * math.sin(a), n[0] * math.sin(a) + n[1] * math.cos(a)])
        el = math.radians(38)
        ray = np.array([az[0] * math.cos(el), az[1] * math.cos(el), -math.sin(el)])
        # A far, narrow spotlight: a directional light lit nothing here (MuJoCo 4.1 Filament).
        # SUN is the brightness (lux) arriving at the window.
        far = 14.0
        mid = np.mean([w[0] for w in win], axis=0)
        wide = max(np.linalg.norm(w[0] - mid) for w in win) + 1.5
        spec.worldbody.add_light(name="sun", type=T.mjLIGHT_SPOT, pos=mid - far * ray, dir=ray,
                                 cutoff=math.degrees(math.atan(wide / far)), softness=0.1,
                                 intensity=SUN * far ** 2, range=40, bulbradius=0.06,
                                 diffuse=[1.0, 0.94, 0.84], castshadow=True)
    return spec




def let_light_through_glass(model_scene, m):
    """Transparent panes otherwise cast solid shadows, so no sun would enter the windows."""
    import mujoco
    for g in range(m.ngeom):
        mat = m.geom_matid[g]
        if mat >= 0 and m.mat_rgba[mat][3] < 0.9 and m.geom_group[g] == VISUAL_GROUP:
            r = model_scene.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, g)
            if r is not None:
                r.set_cast_shadow(False)


class SceneCamera:
    """Renders a kitchen from any viewpoint, in a worker process (see the module docstring).
    `true_depth` is the simulator's perfect depth: it exists to score the depth model offline
    (eval/depth_eval.py) and must never reach the robot or GPT."""

    def __init__(self, width: int, height: int, fov: float) -> None:
        self._size = (width, height, fov)
        self._proc = None
        self.gpu = None                              # name of the device actually rendering
        self._xml = self._state = None               # to start afresh if the graphics driver fails
        self.before = lambda: None                   # called before each picture (the app's live view)

    def load(self, xml) -> None:
        self.close()
        self._xml, self._state = xml, None
        env = dict(os.environ)
        if os.path.exists("/dev/dxg"):
            env.setdefault("GALLIUM_DRIVER", "d3d12")
        self._log = tempfile.TemporaryFile()
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._proc = subprocess.Popen([sys.executable, "-m", "robot.mujoco_render"], cwd=repo, env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log)
        self.gpu = self._ask((str(xml), *self._size))

    def rgb(self, pos, forward, up) -> np.ndarray:
        self.before()
        return self._lit(("rgb", pos, forward, up))

    def rgb_part(self, pos, forward, up, window) -> np.ndarray:
        """Only the part `window` = (x0, y0, x1, y1) (0..1) of the rgb picture, at full resolution:
        what cropping a much higher-resolution photo would give."""
        self.before()
        return self._lit(("rgb_part", pos, forward, up, window))

    def _lit(self, msg) -> np.ndarray:
        """After some hours the graphics driver may start to deliver black pictures, for good (it once made
        ten tests in a row fail). Then start the renderer afresh, and ask again."""
        pic = self._ask(msg)
        if pic.max() < 8 and self._xml is not None:
            print("[renderer] black picture: starting it again", flush=True)
            state = self._state
            self.load(self._xml)
            if state is not None:
                self.set_state(*state)
            pic = self._ask(msg)
        return pic

    def overhead(self, centre, half, cut) -> np.ndarray:
        """Straight-down picture without perspective, `2 * half` metres square, of everything below
        the height `cut`. For people (the app's floor plan): no robot could take it."""
        return self._ask(("overhead", centre, half, cut))

    def stream(self, pos, forward, up, fov, state) -> bytes | None:
        """For moving pictures: order a frame and get the PREVIOUS one, as JPEG (None the first time).
        Same quality as `rgb`; it only never waits for the picture just ordered."""
        return self._ask(("stream", pos, forward, up, fov, state))

    def set_state(self, qpos, mocap_pos, mocap_quat) -> None:
        """Show the robot, its arm and any moved objects where the simulator has them now."""
        self._state = (qpos, mocap_pos, mocap_quat)
        self._ask(("set_state", qpos, mocap_pos, mocap_quat))

    def true_depth(self, pos, forward, up) -> np.ndarray:
        return self._ask(("true_depth", pos, forward, up))

    def _ask(self, msg):
        try:
            pickle.dump(msg, self._proc.stdin)
            self._proc.stdin.flush()
            return pickle.load(self._proc.stdout)
        except (EOFError, BrokenPipeError):
            self._proc.wait()
            self._log.seek(0)
            tail = self._log.read().decode(errors="replace")[-1500:]
            raise RuntimeError(f"the renderer process died (exit {self._proc.returncode}):\n{tail}")

    def close(self) -> None:
        if self._proc is not None:
            self._proc.kill()                        # it holds no state worth saving
            self._proc.wait()
            self._proc.stdin.close()
            self._proc.stdout.close()
            self._log.close()
            self._proc = None


class _Filament:
    """The actual renderer; lives only inside the worker process."""

    NEAR, FAR = 0.01, 30.0                            # (a real lens sees what the hand holds 2-5 cm in front of it)

    def __init__(self, xml: str, width: int, height: int, fov: float) -> None:
        import mujoco
        import mujoco.studio                         # noqa: F401  (registers the Filament module)
        from mujoco import mjrf
        from mujoco.rendering.filament.model_scene import ModelScene
        from mujoco.rendering.filament.renderer import Renderer, View
        self._rf, self._view_cls = mjrf, View
        spec = mujoco.MjSpec.from_file(xml)
        arrange(spec, os.path.basename(xml).replace("_physics.xml", ""))
        add_arm(spec)
        m = self._lights(relight(spec)).compile()
        d = mujoco.MjData(m)
        self._m, self._d, self._mj = m, d, mujoco
        mujoco.mj_forward(m, d)
        ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self._r = Renderer(ctx)
        self._top = self.NEAR * math.tan(math.radians(fov) / 2)
        self._rgb = np.zeros((height, width, 3), np.uint8)
        self._depth = np.zeros((height, width), np.float32)
        self._r.target("rgb", self._rgb)
        self._scene = ModelScene(ctx, m, self._r.scene("room"))
        let_light_through_glass(self._scene, m)
        self._scene.update(d)

    def _lights(self, spec):
        """(The headset's renderer saves on shadows here.)"""
        return spec

    def _render(self, target, pos, forward, up, window=(0, 0, 1, 1), **kw):
        self._r.render([self._view_cls(scene="room", target=target, camera=self._camera(pos, forward, up, window), **kw)])

    def _camera(self, pos, forward, up, window=(0, 0, 1, 1)):
        x0, y0, x1, y1 = (2 * self._top * (v - 0.5) for v in window)      # at the near plane
        return self._rf.Camera(pos=pos, forward=forward, up=up, frustum_bottom=-y1, frustum_top=-y0,
                               frustum_center=(x0 + x1) / 2, frustum_near=self.NEAR, frustum_far=self.FAR)

    def rgb(self, pos, forward, up):
        self._render("rgb", pos, forward, up)
        return self._rgb

    def set_state(self, qpos, mocap_pos, mocap_quat):
        self._d.qpos[:], self._d.mocap_pos[:], self._d.mocap_quat[:] = qpos, mocap_pos, mocap_quat
        self._mj.mj_kinematics(self._m, self._d)
        self._mj.mj_comPos(self._m, self._d)
        self._mj.mj_camlight(self._m, self._d)
        self._scene.update(self._d)

    def rgb_part(self, pos, forward, up, window):
        self._render("rgb", pos, forward, up, window)
        return self._rgb

    def stream(self, pos, forward, up, fov, state):
        if not hasattr(self, "_reel"):
            self._reel = [np.zeros_like(self._rgb) for _ in range(2)]
            for k, buf in enumerate(self._reel):
                self._r.target(f"reel{k}", buf)
            self._frames = []
        self.set_state(*state)
        k = len(self._frames) and 1 - self._frames[-1][0]
        rf, read = self._rf, self._r._reads[f"reel{k}"]
        top = self.NEAR * math.tan(math.radians(fov) / 2)
        view = self._view_cls(scene="room", target="")                # its defaults = what `rgb` uses
        q = rf.RenderRequest()
        q.scene, q.target = self._r.scene("room"), read.target
        q.camera = rf.Camera(pos=pos, forward=forward, up=up, frustum_bottom=-top, frustum_top=top,
                             frustum_center=0, frustum_near=self.NEAR, frustum_far=self.FAR)
        q.viewport.left = q.viewport.bottom = 0
        q.viewport.width, q.viewport.height = read.size
        for name in ("draw_mode", "post_processing", "reflections", "shadows", "skybox", "haze", "headlight",
                     "headlight_color", "headlight_intensity"):
            setattr(q, name, getattr(view, name))
        self._frames.append((k, self._r.context.render([q], [read.request])))
        if len(self._frames) < 2:
            return None
        k, frame = self._frames.pop(0)
        self._r.context.wait_for_frame(frame)
        from PIL import Image
        out = io.BytesIO()
        Image.fromarray(self._reel[k]).save(out, "JPEG", quality=93, subsampling=0)
        return out.getvalue()

    def overhead(self, centre, half, cut, size=1400):
        plan = np.zeros((size, size, 3), np.uint8)
        self._r.target("plan", plan)
        cam = self._rf.Camera(pos=[centre[0], centre[1], cut], forward=[0, 0, -1], up=[0, 1, 0],
                              orthographic=True, frustum_bottom=-half, frustum_top=half,
                              frustum_center=0, frustum_near=0.01, frustum_far=self.FAR)
        self._r.render([self._view_cls(scene="room", target="plan", camera=cam)])
        return plan

    def true_depth(self, pos, forward, up):
        self._r.target("depth", self._depth, self._rf.PixelFormat.PIXEL_FORMAT_R32F)
        self._render("depth", pos, forward, up, draw_mode=self._rf.DrawMode.DRAW_MODE_DEPTH,
                     post_processing=False, skybox=False, haze=False)
        n, f = self.NEAR, self.FAR                   # undo the reversed-Z depth buffer -> metres
        return n * f / (self._depth * (f - n) + n)


def _device_name() -> str:
    from OpenGL.GL import GL_RENDERER, glGetString
    import glfw
    glfw.init()
    glfw.window_hint(glfw.VISIBLE, 0)
    w = glfw.create_window(16, 16, "", None, None)
    glfw.make_context_current(w)
    name = (glGetString(GL_RENDERER) or b"unknown").decode()
    glfw.destroy_window(w)
    return name


def _worker() -> None:
    out = os.fdopen(os.dup(1), "wb")                 # keep the pipe for replies ...
    os.dup2(2, 1)                                    # ... and send library chatter to the log
    read = sys.stdin.buffer

    def reply(x):
        pickle.dump(x, out)
        out.flush()

    xml, w, h, fov = pickle.load(read)
    name = _device_name()
    cam = _Filament(xml, w, h, fov)
    cam.rgb([0, 0, 1.5], [0, 1, 0], [0, 0, 1])       # compile shaders now, not on the first move
    reply(name)
    while True:
        try:
            what, *pose = pickle.load(read)
        except EOFError:
            os._exit(0)                              # skip the library's crashing teardown
        reply(getattr(cam, what)(*pose))


if __name__ == "__main__":
    _worker()
