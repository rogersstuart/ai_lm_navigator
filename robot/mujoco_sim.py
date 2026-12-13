"""Run the robot in the iTHOR kitchens LOCALLY, in MuJoCo, behind AI2-THOR's Controller interface.

AI2-THOR has no ARM build, but Ai2 also released the same rooms (FloorPlan1..430) for MuJoCo
(MolmoSpaces). `MujocoController` answers the handful of THOR calls this project uses -- reset,
step("MoveAhead"/"RotateRight"/...), last_event.frame / .metadata -- so everything above it is
unchanged. Get the rooms with:  python tools/get_mujoco_scenes.py FloorPlan10

Coordinates: THOR (x right, y up, z forward) <-> MuJoCo (x, y forward, z up), i.e. THOR (x, z) is
MuJoCo (x, y), and yaw is clockwise from +z in both. The world is static (no physics stepping):
the robot is a 0.2 m radius cylinder that moves only if its path is clear.

The robot must not see simulator depth, so events carry `depth_frame=None` unless the controller is
built with renderDepthImage=True, which only the offline depth evaluation does.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot.mujoco_render import VISUAL_GROUP, SceneCamera, arrange

RADIUS, BOTTOM, TOP = 0.2, 0.08, 1.6                 # the robot's body (m)
CAM_HEIGHT, BODY_HEIGHT = 1.576, 0.9                 # same as AI2-THOR's default agent
VISIBLE_M = 1.5                                      # THOR's visibilityDistance
GRID = 0.1                                           # free-space grid for spawn + shortest paths


def scenes_dir() -> Path:
    return Path(os.getenv("NAV_SCENES", "~/.cache/ai_lm_navigator/molmospaces")).expanduser()


class MujocoController:
    def __init__(self, scene="FloorPlan10", width=640, height=640, fieldOfView=90,
                 renderDepthImage=False, start_seed=0, **_thor_only):
        self.camera = SceneCamera(width, height, fieldOfView)
        self.fov, self.want_depth, self.start_seed = fieldOfView, renderDepthImage, start_seed
        self.scene = None
        self.reset(scene)

    # --- loading ----------------------------------------------------------------
    def reset(self, scene=None, start_seed=None):
        import mujoco
        self._mj = mujoco
        if start_seed is not None:
            self.start_seed = start_seed
        if scene is not None and scene != self.scene:
            xml = scenes_dir() / "scenes" / "ithor" / f"{scene}_physics.xml"
            if not xml.exists():
                raise FileNotFoundError(f"{scene} is not downloaded ({xml}). Run:  "
                                        f"python tools/get_mujoco_scenes.py {scene}")
            spec = mujoco.MjSpec.from_file(str(xml))
            arrange(spec, scene)
            body = spec.worldbody.add_body(name="robot")
            body.add_geom(name="robot", type=mujoco.mjtGeom.mjGEOM_CYLINDER, group=5,
                          size=[RADIUS, (TOP - BOTTOM) / 2, 0], contype=0, conaffinity=0)
            self.m = spec.compile()
            self.d = mujoco.MjData(self.m)
            mujoco.mj_forward(self.m, self.d)
            self._index(json.loads(xml.with_name(f"{scene}_physics_metadata.json").read_text()))
            self.camera.load(xml)
            self._free = None
            self.scene = scene
            print(f"[mujoco] {scene} loaded, rendering on {self.camera.gpu}")
        self.x, self.z, self.yaw = self._spawn()
        self.horizon = 0.0
        return self._event(True)

    def _index(self, meta):
        """Solid-geometry boxes for collision tests, and the list of nameable objects."""
        m, d = self.m, self.d
        self.robot_geom = m.geom("robot").id
        R = np.abs(d.geom_xmat.reshape(-1, 3, 3))
        centre = d.geom_xpos + np.einsum("nij,nj->ni", d.geom_xmat.reshape(-1, 3, 3),
                                         m.geom_aabb[:, :3])
        half = np.einsum("nij,nj->ni", R, m.geom_aabb[:, 3:])
        solid = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self._solid = np.flatnonzero(solid)
        self._lo, self._hi = (centre - half)[solid], (centre + half)[solid]
        self._box = centre - half, centre + half

        root = np.arange(m.nbody)                    # each body -> its top-level ancestor
        for b in range(1, m.nbody):
            root[b] = b if m.body_parentid[b] == 0 else root[m.body_parentid[b]]
        self._geom_root = root[m.geom_bodyid]
        self._see_through = np.array([m.geom_matid[g] >= 0 and m.mat_rgba[m.geom_matid[g]][3] < 0.9
                                      for g in range(m.ngeom)])
        self.objects = []
        rng = np.random.default_rng(0)
        for name, o in meta["objects"].items():
            b = self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_BODY, name)
            if b < 0 or not o.get("category"):
                continue
            geoms = np.flatnonzero((self._geom_root == root[b]) & (m.geom_group == VISUAL_GROUP))
            if not geoms.size:
                continue
            lo, hi = (centre - half)[geoms].min(0), (centre + half)[geoms].max(0)
            pts = [(lo + hi) / 2]                    # sample surface points for the visibility test
            for g in geoms:
                if m.geom_type[g] == self._mj.mjtGeom.mjGEOM_MESH:
                    k = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                    v = v[rng.choice(len(v), min(len(v), 12), replace=False)]
                    pts.extend(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            # Structural parts are named like "Sink_f2ecbf04"; drop the hash. Unnamed meshes: skip.
            kind = re.sub(r"_[0-9a-f]{8}$", "", o["category"])
            if kind.lower().startswith("mesh"):
                continue
            self.objects.append({"id": name, "type": kind, "root": root[b],
                                 "size": hi - lo, "pos": (lo + hi) / 2, "points": np.array(pts)[:60]})

    # --- collisions and free space ------------------------------------------------
    def _clear(self, x, z) -> bool:
        """Can the robot's body stand at (x, z) without touching anything?"""
        lo, hi = np.array([x - RADIUS, z - RADIUS, BOTTOM]), np.array([x + RADIUS, z + RADIUS, TOP])
        near = self._solid[((self._lo < hi) & (self._hi > lo)).all(axis=1)]
        if not near.size:
            return True
        self.d.geom_xpos[self.robot_geom] = (x, z, (BOTTOM + TOP) / 2)
        return all(self._mj.mj_geomDistance(self.m, self.d, self.robot_geom, int(g), 0.05, None) > 0
                   for g in near)

    def _free_cells(self):
        """{(i, j)} cells the robot can stand in, over the floor; the largest connected region."""
        if self._free is None:
            # Floor meshes have no reliable name, so floor = whatever visible surface lies at z ~ 0.
            vis = self.m.geom_group == VISUAL_GROUP
            lo = np.maximum(self._box[0][vis].min(0), -20)
            hi = np.minimum(self._box[1][vis].max(0), 20)
            group = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8)
            hit = np.zeros(1, np.int32)
            cells = set()
            for i in range(int(lo[0] / GRID), int(hi[0] / GRID) + 1):
                for j in range(int(lo[1] / GRID), int(hi[1] / GRID) + 1):
                    p = np.array([i * GRID, j * GRID, 0.5])
                    h = self._mj.mj_ray(self.m, self.d, p, np.array([0, 0, -1.0]), group, 1, -1, hit)
                    if abs(h - 0.5) < 0.06 and self._clear(p[0], p[1]):
                        cells.add((i, j))
            best = set()
            while cells:
                stack = [cells.pop()]
                comp = set(stack)
                while stack:
                    i, j = stack.pop()
                    for nb in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                        if nb in cells:
                            cells.remove(nb)
                            comp.add(nb)
                            stack.append(nb)
                best = max(best, comp, key=len)
            if not best:
                raise RuntimeError(f"{self.scene}: found nowhere for the robot to stand")
            self._free = best
        return self._free

    def _spawn(self):
        """A repeatable starting spot with some elbow room (varies with start_seed)."""
        free = self._free_cells()
        roomy = [c for c in free if all((c[0] + a, c[1] + b) in free
                                        for a in range(-2, 3) for b in range(-2, 3))]
        rng = random.Random(f"{self.scene}/{self.start_seed}")
        i, j = rng.choice(sorted(roomy or free))
        return i * GRID, j * GRID, float(rng.choice((0, 90, 180, 270)))

    def _path_to(self, pos):
        """Shortest walkable path [(x, z)] from here to the free cell nearest to `pos`."""
        free = self._free_cells()
        start = min(free, key=lambda c: math.dist((c[0] * GRID, c[1] * GRID), (self.x, self.z)))
        goal = min(free, key=lambda c: math.dist((c[0] * GRID, c[1] * GRID), pos[:2]))
        cost, came, heap = {start: 0.0}, {start: None}, [(0.0, start)]
        while heap:
            g, c = heapq.heappop(heap)
            if c == goal:
                break
            if g > cost[c]:
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (c[0] + di, c[1] + dj)
                    if nb in free and g + math.hypot(di, dj) < cost.get(nb, 1e9) - 1e-9:
                        cost[nb] = g + math.hypot(di, dj)
                        came[nb] = c
                        heapq.heappush(heap, (cost[nb], nb))
        path, c = [], goal
        while c is not None:
            path.append((c[0] * GRID, c[1] * GRID))
            c = came[c]
        return path[::-1]

    # --- THOR-style stepping --------------------------------------------------------
    def step(self, action, degrees=30.0, moveMagnitude=0.25, objectId=None, **_):
        ok, ret = True, None
        if action in ("RotateRight", "RotateLeft"):
            self.yaw = (self.yaw + (degrees if action == "RotateRight" else -degrees)) % 360
        elif action in ("MoveAhead", "MoveBack"):
            s = moveMagnitude if action == "MoveAhead" else -moveMagnitude
            dx, dz = s * math.sin(math.radians(self.yaw)), s * math.cos(math.radians(self.yaw))
            n = max(1, math.ceil(abs(s) / 0.05))     # check along the way: no jumping through walls
            ok = all(self._clear(self.x + dx * k / n, self.z + dz * k / n) for k in range(1, n + 1))
            if ok:
                self.x, self.z = self.x + dx, self.z + dz
        elif action in ("LookDown", "LookUp"):
            h = self.horizon + (degrees if action == "LookDown" else -degrees)
            ok = -30 <= h <= 60
            self.horizon = h if ok else self.horizon
        elif action == "GetShortestPathToObject":
            o = next((o for o in self.objects if o["id"] == objectId), None)
            ok = o is not None
            ret = {"corners": [{"x": x, "y": 0.0, "z": z} for x, z in self._path_to(o["pos"])]} \
                if ok else None
        elif action != "Pass":
            raise ValueError(f"MujocoController does not support the action {action!r}")
        return self._event(ok, ret)

    def _axes(self):
        a, p = math.radians(self.yaw), math.radians(self.horizon)
        fwd = np.array([math.sin(a) * math.cos(p), math.cos(a) * math.cos(p), -math.sin(p)])
        up = np.array([math.sin(a) * math.sin(p), math.cos(a) * math.sin(p), math.cos(p)])
        return np.array([self.x, self.z, CAM_HEIGHT]), fwd, up

    def zoom_image(self, window) -> np.ndarray:
        """A sharp close-up of part of the current picture; the camera itself doesn't move."""
        return self.camera.rgb_part(*self._axes(), window)

    def _sees(self, o, eye, fwd, up) -> bool:
        """Is any sampled point of the object in frame with nothing solid in front of it?"""
        group = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8)
        t = math.tan(math.radians(self.fov) / 2)
        hit = np.zeros(1, np.int32)
        for p in o["points"]:
            v = p - eye
            depth = v @ fwd
            if depth < 0.05 or abs(v @ up) > t * depth or abs(v @ np.cross(fwd, up)) > t * depth:
                continue
            start, left = eye.copy(), 1.0            # march through glass, stop at anything solid
            for _ in range(6):
                f = self._mj.mj_ray(self.m, self.d, start, v, group, 1, -1, hit)
                if f < 0 or f >= left - 0.01 or self._geom_root[hit[0]] == o["root"]:
                    return True
                if not self._see_through[hit[0]]:
                    break
                start, left = start + v * (f + 1e-3), left - f - 1e-3
        return False

    def _event(self, ok, ret=None):
        eye, fwd, up = self._axes()
        agent = np.array([self.x, self.z, BODY_HEIGHT])
        objs = []
        for o in self.objects:
            dist = float(np.linalg.norm(o["pos"] - agent))
            objs.append({"objectId": o["id"], "objectType": o["type"], "distance": dist,
                         "visible": dist < VISIBLE_M and self._sees(o, eye, fwd, up),
                         "position": {"x": float(o["pos"][0]), "y": float(o["pos"][2]),
                                      "z": float(o["pos"][1])},
                         "axisAlignedBoundingBox": {"size": dict(zip(
                             "xzy", (float(q) for q in o["size"])))}})
        self.last_event = SimpleNamespace(
            frame=self.camera.rgb(eye, fwd, up),
            depth_frame=self.camera.true_depth(eye, fwd, up) if self.want_depth else None,
            metadata={"lastActionSuccess": ok, "actionReturn": ret, "fov": float(self.fov),
                      "objects": objs, "sceneName": self.scene,
                      "agent": {"position": {"x": self.x, "y": BODY_HEIGHT, "z": self.z},
                                "rotation": {"x": 0.0, "y": self.yaw, "z": 0.0},
                                "cameraHorizon": self.horizon}})
        return self.last_event

    def stop(self):
        self.camera.close()
