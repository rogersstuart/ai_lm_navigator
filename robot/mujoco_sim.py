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

import cv2
import numpy as np

from robot import arm as scara
from robot.arm import JOINTS, OPENING, STOWED, add_arm
from robot.mujoco_render import VISUAL_GROUP, SceneCamera, arrange

# The robot's body (m). Its base disc reaches down to 2 cm (robot/arm.py): at 8 cm, as it was, potatoes and eggs passed
# under it unnoticed.
RADIUS, BOTTOM, TOP = 0.2, 0.02, 1.6
CAM_HEIGHT, BODY_HEIGHT = 1.576, 0.9                 # same as AI2-THOR's default agent
VISIBLE_M = 1.5                                      # THOR's visibilityDistance
GRID = 0.1                                           # free-space grid for spawn + shortest paths

# Parts of the building and furniture, as opposed to things someone would ask a robot to find.
_STRUCTURE = re.compile(r"standard|wall|ceiling|floor|door|window|knob|cabinet|drawer|light|faucet|tap$|"
                        r"mesh|splash|panel|treatment|platform|counter|shelving|\d", re.I)


def _narrowest(pts) -> float:
    """Smallest width of a thing seen from any side: what fingers closing on it must span."""
    a = np.radians(np.arange(0, 180, 10))
    return float(np.ptp(pts[:, :2] @ np.stack([np.cos(a), np.sin(a)]), axis=0).min())


def scenes_dir() -> Path:
    return Path(os.getenv("NAV_SCENES", "~/.cache/ai_lm_navigator/molmospaces")).expanduser()


class MujocoController:
    def __init__(self, scene="FloorPlan10", width=640, height=640, fieldOfView=90,
                 renderDepthImage=False, start_seed=0, **_thor_only):
        self.camera = SceneCamera(width, height, fieldOfView)
        self.fov, self.want_depth, self.start_seed = fieldOfView, renderDepthImage, start_seed
        self.scene = None
        self._outside = None
        # The app's live view: fn(seconds=None) after each motion; fn() before a sharp photo, which a
        # robot takes standing still.
        self.on_motion = self.on_photo = None
        self.reset(scene)

    # --- loading ----------------------------------------------------------------
    def reset(self, scene=None, start_seed=None, start=None):
        """`start` = (x, z, yaw) puts the robot there instead of at a seeded random spot."""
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
            add_arm(spec)
            body = spec.worldbody.add_body(name="robot")
            body.add_geom(name="robot", type=mujoco.mjtGeom.mjGEOM_CYLINDER, group=5,
                          size=[RADIUS, (TOP - BOTTOM) / 2, 0], contype=0, conaffinity=0)
            self.m = spec.compile()
            self.d = mujoco.MjData(self.m)
            mujoco.mj_forward(self.m, self.d)
            self._index(json.loads(xml.with_name(f"{scene}_physics_metadata.json").read_text()))
            self.camera.load(xml)
            self._free = None
            from robot.camera_model import hand_camera, head_camera
            self._cams, self._fx_rng = {"head": head_camera(), "hand": hand_camera()}, np.random.default_rng(0)
            for cam in self._cams.values():
                cam.reset(self._fx_rng)
            self.scene = scene
            print(f"[mujoco] {scene} loaded, rendering on {self.camera.gpu}")
        self._mj.mj_resetData(self.m, self.d)          # objects back in place, arm folded
        if self.layout is not None:                   # (as people have rearranged them)
            self.d.qpos[self._room_q] = self.layout
        self._fold_arm()
        self._mj.mj_forward(self.m, self.d)
        self._sync_objects()
        if start is None:
            self.x, self.z, self.yaw = self._spawn()
        else:
            self.place(*start)
        self.horizon = self.HEAD_TILT
        return self._event(True)

    def _index(self, meta):
        """Solid-geometry boxes for collision tests, and the list of nameable objects."""
        m, d = self.m, self.d
        self.robot_geom = m.geom("robot").id
        R = np.abs(d.geom_xmat.reshape(-1, 3, 3))
        centre = d.geom_xpos + np.einsum("nij,nj->ni", d.geom_xmat.reshape(-1, 3, 3),
                                         m.geom_aabb[:, :3])
        half = np.einsum("nij,nj->ni", R, m.geom_aabb[:, 3:])
        own = m.body_rootid[m.geom_bodyid] == m.body("base").id
        solid = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & ~own
        self._solid = np.flatnonzero(solid)
        self._lo, self._hi = (centre - half)[solid], (centre + half)[solid]
        self._box = centre - half, centre + half
        moves = m.body_dofnum > 0                    # what can be moved: chairs, doors, drawers, a mug
        movable = np.zeros(m.nbody, bool)
        for b in range(1, m.nbody):
            movable[b] = moves[b] or movable[m.body_parentid[b]]
        self._moving = np.flatnonzero(movable[m.geom_bodyid[self._solid]])   # (indices into _solid)
        self.later = []                               # changes to the room asked for from elsewhere (see rearrange)
        self.changes = 0                              # how many there have been
        own = m.body_rootid[m.body("base").id]
        self._room_q = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + (7 if m.jnt_type[j] == 0 else 1))
                                       for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] != own] or [[]]).astype(int)
        self.layout = None                            # where people put things (kept until another room is loaded)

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
            pts, mesh = [], []                       # sample surface points for the visibility test
            for g in geoms:
                if m.geom_type[g] == self._mj.mjtGeom.mjGEOM_MESH:
                    k = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                    mesh.append(v @ d.geom_xmat[g].reshape(3, 3).T)
                    v = v[rng.choice(len(v), min(len(v), 12), replace=False)]
                    pts.extend(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            if len(mesh) == len(geoms):              # (the box around a tilted mesh is too big: a 10 cm mug was 19)
                every = np.concatenate([v + d.geom_xpos[g] for v, g in zip(mesh, geoms)])
                lo, hi = every.min(0), every.max(0)
            pts.insert(0, (lo + hi) / 2)
            # Structural parts are named like "Sink_f2ecbf04"; drop the hash. Unnamed meshes: skip.
            kind = re.sub(r"_[0-9a-f]{8}$", "", o["category"])
            if kind.lower().startswith("mesh"):
                continue
            self.objects.append({"body": b, "home": d.xpos[b].copy(), "id": name, "type": kind, "root": root[b],
                                 "size": hi - lo, "pos": (lo + hi) / 2, "points": np.array(pts)[:60],
                                 "turned": d.xmat[b].reshape(3, 3).copy(),
                                 "shape": every if m.body_dofnum[b] == 6 and len(mesh) == len(geoms) else None,
                                 "narrow": _narrowest(np.concatenate(mesh)) if len(geoms) == len(mesh)
                                 else float(min((hi - lo)[:2]))})

    # --- collisions and free space ------------------------------------------------
    def _clear(self, x, z) -> bool:
        """Can the robot's body stand at (x, z) without touching anything?"""
        if len(self._moving):                         # where movable things are now (somebody may have moved a chair)
            m, d, g = self.m, self.d, self._solid[self._moving]
            R = d.geom_xmat[g].reshape(-1, 3, 3)
            centre = d.geom_xpos[g] + np.einsum("nij,nj->ni", R, m.geom_aabb[g, :3])
            half = np.einsum("nij,nj->ni", np.abs(R), m.geom_aabb[g, 3:])
            self._lo[self._moving], self._hi[self._moving] = centre - half, centre + half
        lo, hi = np.array([x - RADIUS, z - RADIUS, BOTTOM]), np.array([x + RADIUS, z + RADIUS, TOP])
        near = self._solid[((self._lo < hi) & (self._hi > lo)).all(axis=1)]
        if not near.size:
            return True
        self.d.geom_xpos[self.robot_geom] = (x, z, (BOTTOM + TOP) / 2)
        fromto = np.zeros(6)
        for g in near:
            if self._mj.mj_geomDistance(self.m, self.d, self.robot_geom, int(g), 0.05, fromto) <= 0:
                self.touched, self.touched_geom = fromto[3:5].copy(), int(g)     # (where: for the bumper's side)
                return False
        return True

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

    def place(self, x, z, yaw):
        """Stand the robot at (x, z) facing `yaw`, if there is reachable floor there."""
        if (round(x / GRID), round(z / GRID)) not in self._free_cells() or not self._clear(x, z):
            raise ValueError(f"the robot cannot stand at ({x:.2f}, {z:.2f})")
        self.x, self.z, self.yaw = float(x), float(z), float(yaw) % 360

    # --- for people choosing a room, a start and a target (never shown to robot or GPT) ----
    def floor_plan(self, cut=1.45):
        """(picture from straight above with everything higher than `cut` sliced off,
        (x0, z0, x1, z1) it covers). Pixels map linearly to metres."""
        pts = np.array([[i * GRID, j * GRID] for i, j in self._free_cells()]
                       + [o["pos"][:2] for o in self.objects if o["size"].max() < 2.5])
        lo, hi = pts.min(0) - 0.45, pts.max(0) + 0.45
        mid, half = (lo + hi) / 2, float((hi - lo).max() / 2)
        away = self.d.mocap_pos.copy() + [0, 0, -50.0]               # the robot is drawn by the app
        self.camera.set_state(self.d.qpos.copy(), away, self.d.mocap_quat.copy())
        pic = self.camera.overhead(mid, half, cut)
        self._show()
        n = pic.shape[0]
        u0, v0 = ((lo - (mid - half)) / (2 * half) * n).round().astype(int)
        u1, v1 = ((hi - (mid - half)) / (2 * half) * n).round().astype(int)
        return pic[n - v1:n - v0, u0:u1], (*map(float, lo), *map(float, hi))

    def targets(self):
        """[{type, at, can_grab, in_sight}] of things worth searching for. `in_sight` = it can be
        seen from a fair share of the floor near it, i.e. it isn't shut away in a cupboard."""
        free = np.array(sorted(self._free_cells())) * GRID
        rng, out = np.random.default_rng(0), []
        for o in self.objects:
            if _STRUCTURE.search(o["type"]) or o["size"].max() > 2.5:
                continue
            away = np.linalg.norm(free - o["pos"][:2], axis=1)
            near = free[(away > 0.7) & (away < 3.0)]
            near = near[rng.permutation(len(near))[:24]]
            seen = sum(self._in_line(o, np.array([x, z, CAM_HEIGHT])) for x, z in near)
            b = o["body"]
            out.append({"id": o["id"], "type": o["type"], "at": [float(v) for v in o["pos"]],
                        "can_grab": bool(self.m.body_dofnum[b] == 6 and o["size"][2] > 0.04
                                         and o["narrow"] < OPENING - 0.012),
                        "in_sight": bool(len(near)) and seen >= max(2, len(near) // 8)})
        return out

    def _in_line(self, o, eye) -> bool:
        """Could the camera at `eye`, turned toward the object, see it?"""
        to = o["pos"] - eye
        yaw = math.atan2(to[0], to[1])
        return self._sees(o, eye, np.array([math.sin(yaw), math.cos(yaw), 0.0]), np.array([0, 0, 1.0]))

    def top_at(self, x, z, below, ignore=-1) -> float:
        """Height of the highest thing at (x, z) that is lower than `below`; `ignore`: object root body."""
        group, hit = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8), np.zeros(1, np.int32)
        for _ in range(8):
            f = self._mj.mj_ray(self.m, self.d, np.array([x, z, below]), np.array([0, 0, -1.0]), group, 1, -1, hit)
            if f < 0:
                return 0.0
            below -= f
            if self._geom_root[hit[0]] != ignore:
                return below
            below -= 0.002
        return 0.0

    def view_spots(self, oid, near=0.8, far=3.5, clear=0.85):
        """Floor cells (i, j) from where nearly all of object `oid` is in plain view: fair starting places
        for a grabbing test."""
        o = next(o for o in self.objects if o["id"] == oid)
        bits = [{**o, "points": p[None]} for p in o["points"][::max(1, len(o["points"]) // 12)]]
        return [(i, j) for i, j in sorted(self._free_cells())
                if near < math.dist((i * GRID, j * GRID), o["pos"][:2]) < far
                and np.mean([self._in_line({**b, "pos": o["pos"]}, np.array([i * GRID, j * GRID, CAM_HEIGHT]))
                             for b in bits]) >= clear]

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
        ok, ret, bumper = True, None, None
        self.apply_later()
        was = self.x, self.z, self.yaw
        if action in ("RotateRight", "RotateLeft"):
            self.yaw = (self.yaw + (degrees if action == "RotateRight" else -degrees)) % 360
        elif action in ("MoveAhead", "MoveBack"):
            s = moveMagnitude if action == "MoveAhead" else -moveMagnitude
            dx, dz = s * math.sin(math.radians(self.yaw)), s * math.cos(math.radians(self.yaw))
            # The bumper ring: it drives until the ring touches something, then stops (and says so). Checked every
            # 2 cm on the way: no jumping through walls.
            n = max(1, math.ceil(abs(s) / 0.02))
            for k in range(1, n + 1):
                if not self._clear(self.x + dx * k / n, self.z + dz * k / n):
                    ok = False
                    # Which part of the ring was pressed: it has three switches, left, front and right.
                    to = self.touched - (self.x + dx * k / n, self.z + dz * k / n)
                    side = (math.degrees(math.atan2(to[0], to[1])) - self.yaw + (180 if s < 0 else 0) + 180) % 360 - 180
                    bumper = "left" if side < -25 else "right" if side > 25 else "front"
                    self.x, self.z = self.x + dx * (k - 1) / n, self.z + dz * (k - 1) / n
                    break
            else:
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
        if (self.x, self.z, self.yaw) != was and np.abs(self.real_arm()["q"] - STOWED).max() > 0.05:
            self._carry_arm(was)
        e = self._event(ok, ret)
        e.metadata["bumper"] = bumper                 # None, or which part of the ring was pressed
        if self.on_step:
            self.on_step(self.x, self.z, self.yaw)
        if self.on_motion and ok and action.startswith(("Rotate", "Move")):
            self.on_motion()
        return e

    # --- rearranging the room (for people: robot/GPT only see what happens) --------------------------------
    def movables(self) -> list:
        """[{id, type, at, kind}] of what people may rearrange: "move" (lift it and put it elsewhere: a chair, a mug) or
        "open" (doors, drawers, the fridge: open and shut)."""
        m, out = self.m, []
        for o in self.objects:
            b = o["body"]
            joints = [j for j in range(m.njnt) if self._root_of(m.jnt_bodyid[j]) == o["root"]]
            kinds = {int(m.jnt_type[j]) for j in joints}
            if 0 in kinds and o["size"].max() < 2.0:
                kind = "move"
            elif kinds & {2, 3}:
                kind = "open"
            else:
                continue
            out.append({"id": o["id"], "type": o["type"], "at": [float(v) for v in o["pos"]], "kind": kind,
                        "size": [float(v) for v in o["size"]]})
        return out

    def _root_of(self, body):
        while self.m.body_parentid[body] != 0:
            body = self.m.body_parentid[body]
        return body

    def rearrange(self, change) -> None:
        """Do `change` ({"id", "x", "z", "turn"} to move something, {"id", "open": True} to open or shut it) at the next
        moment the simulator is between two steps. (From any thread: it may be in the middle of a job.)"""
        self.later.append(change)

    def apply_later(self) -> list:
        """Changes asked for meanwhile; [what was done, or why not]."""
        done = []
        while self.later:
            done.append(self._change(self.later.pop(0)))
        return done

    def _change(self, change) -> str:
        m, d = self.m, self.d
        o = next((o for o in self.objects if o["id"] == change.get("id")), None)
        if o is None:
            return "unknown"
        root = o["root"]
        joints = [j for j in range(m.njnt) if self._root_of(m.jnt_bodyid[j]) == root]
        before = d.qpos.copy()
        if "open" in change:
            for j in joints:
                if m.jnt_type[j] not in (2, 3) or not m.jnt_limited[j]:
                    continue
                a, lo, hi, q0 = m.jnt_qposadr[j], *m.jnt_range[j], m.qpos0[m.jnt_qposadr[j]]
                far = lo if abs(lo - q0) > abs(hi - q0) else hi
                d.qpos[a] = q0 if abs(d.qpos[a] - q0) > 0.3 * abs(far - q0) else far
                d.qvel[m.jnt_dofadr[j]] = 0
        else:
            free = next((j for j in joints if m.jnt_type[j] == 0), None)
            if free is None:
                return "it can't be moved"
            a = m.jnt_qposadr[free]
            x, z = float(change["x"]), float(change["z"])
            bottom = float(o["pos"][2] - o["size"][2] / 2)
            d.qpos[a:a + 2] += np.array([x, z]) - o["pos"][:2]
            # onto whatever is there now, as low as it goes (the floor, a counter)
            d.qpos[a + 2] += self.top_at(x, z, 2.4, ignore=root) - bottom + 0.005
            turn = math.radians(float(change.get("turn", 0.0)))
            if turn:
                q = d.qpos[a + 3:a + 7].copy()
                c, s = math.cos(turn / 2), math.sin(turn / 2)
                d.qpos[a + 3:a + 7] = [c * q[0] - s * q[3], c * q[1] - s * q[2], c * q[2] + s * q[1], c * q[3] + s * q[0]]
            d.qvel[m.jnt_dofadr[free]:m.jnt_dofadr[free] + 6] = 0
        self._mj.mj_forward(m, d)
        if not self._clear(self.x, self.z):           # not onto the robot
            d.qpos[:] = before
            self._mj.mj_forward(m, d)
            return "the robot is in the way"
        for _ in range(int(0.3 / m.opt.timestep)):    # (let it settle)
            self._mj.mj_step(m, d)
        self._sync_objects()
        self._free = None
        self.changes += 1
        self.layout = d.qpos[self._room_q].copy()
        return "done"

    def _carry_arm(self, was) -> None:
        """The body has moved from `was` with the arm out: take the arm along in real time and with real contacts, so
        that it hits what is in its way (folded, it is inside the robot's own outline)."""
        x, z, yaw = self.x, self.z, self.yaw
        turn = (yaw - was[2] + 180) % 360 - 180
        dt = self.m.opt.timestep
        n = int(max(abs(turn) / 40.0, math.dist((x, z), was[:2]) / 0.25, 0.1) / dt)        # (unhurried: deg/s, m/s)
        for i in range(1, n + 1):
            u = 0.5 - 0.5 * math.cos(math.pi * i / n)
            self.x, self.z, self.yaw = was[0] + (x - was[0]) * u, was[1] + (z - was[1]) * u, was[2] + turn * u
            self._place_base()
            self._mj.mj_step(self.m, self.d)
        self.x, self.z, self.yaw = x, z, yaw
        for _ in range(int(0.15 / dt)):               # (and let it swing out)
            self._mj.mj_step(self.m, self.d)
        self._sync_objects()

    def _axes(self):
        a, p = math.radians(self.yaw), math.radians(self.horizon)
        fwd = np.array([math.sin(a) * math.cos(p), math.cos(a) * math.cos(p), -math.sin(p)])
        up = np.array([math.sin(a) * math.sin(p), math.cos(a) * math.sin(p), math.cos(p)])
        return np.array([self.x, self.z, CAM_HEIGHT]), fwd, up

    def zoom_image(self, window) -> np.ndarray:
        """A sharp close-up of part of the current picture; the camera itself doesn't move."""
        if self.on_photo:
            self.on_photo()
        return self._real(self.camera.rgb_part(*self._axes(), window), meter=False, window=window)

    HEAD_PAIR = 0.12                                  # metres from the main camera to a second one on its right (0 = none)
    # The head (both cameras on one bar) tilts on a servo, -30 (up) to 60 degrees (down): `LookDown` / `LookUp`. The robot
    # reads its angle (cameraHorizon), as it reads the arm's joints. HEAD_TILT: where it rests.
    HEAD_TILT = 0.0
    _PAIR_TURN = np.radians([0.04, -0.05, 0.03])      # what calibrating the pair leaves; the robot does not know it

    def head_right_image(self) -> np.ndarray | None:
        """The picture of the second camera on the head. Both are bolted to one bar: calibrated once, for good."""
        if not self.HEAD_PAIR:
            return None
        eye, fwd, up = self._axes()
        right = np.cross(fwd, up)
        nod, turn, roll = self._PAIR_TURN
        fwd2 = fwd + nod * up + turn * right
        fwd2 /= np.linalg.norm(fwd2)
        up2 = up - nod * fwd + roll * right
        up2 -= (up2 @ fwd2) * fwd2
        # (exposure and white balance as the first camera's: the pair is set alike)
        return self._real(self.camera.rgb(eye + self.HEAD_PAIR * right, fwd2, up2 / np.linalg.norm(up2)), meter=False)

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

    # --- the arm ------------------------------------------------------------------------
    _play, _loose = np.zeros(6), None                 # see `loosen`
    on_step = None                                    # called with the true (x, z, yaw) after every turn or move: for
    #                                                   simulated wheel encoders, which count all the time
    # A distance sensor in the hand made no difference (135 grabs with realistic hardware: 104 with it, 110 without), so
    # the robot has none. `python -m robot.drills grab ... --tof` puts it back.
    has_tof, _tof_rng = False, np.random.default_rng(0)

    def _fold_arm(self):
        for name, v in zip(JOINTS, STOWED):
            self.d.joint(name).qpos = v
        for side in ("left", "right"):
            self.d.joint(side).qpos = 0.0
        self._arm_goal = {"q": STOWED.copy(), "open": 0.0}
        self._command_arm()

    def _command_arm(self, speed=0.0):
        act = self.d.actuator
        for name, v in zip(JOINTS, self._arm_goal["q"] - self._play + scara.TRAIL * speed):
            act(name).ctrl = v
        for side in ("left", "right"):
            act(side).ctrl = self._arm_goal["open"] / 2

    def _place_base(self):
        a = math.radians(self.yaw) / 2
        i = self.m.body("base").mocapid[0]
        self.d.mocap_pos[i] = (self.x, self.z, 0)
        self.d.mocap_quat[i] = (math.cos(a), 0, 0, -math.sin(a))       # yaw is clockwise

    def arm(self) -> dict:
        """What the arm's own encoders read: the six joints (robot/arm.py) and the gap between the
        fingers (m)."""
        real = self.real_arm()
        return {**real, "q": real["q"] + self._play}

    def real_arm(self) -> dict:
        """Where the arm really is: the same, unless `loosen` was called."""
        q = self.d.joint
        return {"q": np.array([float(q(n).qpos[0]) for n in JOINTS]),
                "open": float(q("left").qpos[0] + q("right").qpos[0])}

    def loosen(self, seed=0, zero=0.2, play=0.25) -> None:
        """Make the arm like one built from cheap servos: every joint's zero is off by about `zero` degrees (what
        calibration leaves), and the gears have `play` degrees of slack, lying somewhere else after every move.
        (The lift: millimetres instead.) Its encoders know nothing of either. None = a perfect arm again."""
        self._loose = None
        self._play = np.zeros(6)
        if seed is not None:
            rng = np.random.default_rng(seed)
            unit = np.array([0.001, *[math.radians(1.0)] * 5])
            self._loose = rng, rng.normal(0.0, zero, 6) * unit, play * unit
            self._shift_play()

    def _shift_play(self) -> None:
        if self._loose is not None:
            rng, zero, play = self._loose
            self._play = zero + rng.uniform(-play, play)

    def move_arm(self, path=None, times=None, open=None, seconds=0.0, film=None, give=None) -> dict:
        """Follow a path of joint positions (n, 6), being at path[i] at times[i], with real contact
        physics; then hold for `seconds` more. `open` = gap between the fingers to go to meanwhile.
        `give`: stop as soon as the arm is pushed this far off its path (multiples of 0.1 rad / 3 cm)
        -- that is how it feels an obstacle. Returns the encoders, and "stopped": how much of the path
        was done if so, else None. `film()` is called ~8 times a second, `on_motion` ~30 times."""
        if open is not None:
            self._arm_goal["open"] = float(np.clip(open, 0.0, OPENING))
        path = np.atleast_2d(self._arm_goal["q"] if path is None else path)
        times = np.zeros(1) if times is None else np.asarray(times, float)
        self._place_base()
        if len(path) > 1:
            self._shift_play()
        self._command_arm()
        dt = self.m.opt.timestep
        n, every, live = int((times[-1] + seconds) / dt), int(0.125 / dt), max(1, round(1 / 30 / dt))
        scale, off, stopped = np.array([0.03, .1, .1, .1, .1, .1]), 0, None
        for i in range(n):
            if self.later and i % 50 == 0:            # (somebody rearranges the room meanwhile)
                self.apply_later()
            t = (i + 1) * dt
            before = self._arm_goal["q"]
            self._arm_goal["q"] = np.array([np.interp(t, times, path[:, k]) for k in range(6)]) \
                if len(path) > 1 and t <= times[-1] else path[-1].copy()
            self._command_arm((self._arm_goal["q"] - before) / dt if i else 0.0)
            self._mj.mj_step(self.m, self.d)
            if give and i % 10 == 9:
                lag = np.abs(self.arm()["q"] - self._arm_goal["q"]) / scale
                off = off + 1 if lag.max() > give else 0
                if off >= 5:                          # for a tenth of a second: not just a wobble
                    stopped = min(1.0, t / max(times[-1], dt))
                    self._arm_goal["q"] = self.arm()["q"]
                    self._command_arm()
                    break
            if film and i % every == every - 1:
                film()
            if self.on_motion and i % live == live - 1:
                self.on_motion(live * dt)
        self._sync_objects()
        self._event(True)
        return {**self.arm(), "stopped": stopped}

    def _sync_objects(self):
        """Follow things that physics (or a reset) has moved."""
        for o in self.objects:
            at, turned = self.d.xpos[o["body"]], self.d.xmat[o["body"]].reshape(3, 3)
            if o["shape"] is not None and np.abs(turned - o["turned"]).max() > 0.01:      # tipped over, rolled, turned
                turn = turned @ o["turned"].T
                for k in ("points", "shape"):
                    o[k] = at + (o[k] - o["home"]) @ turn.T
                lo, hi = o["shape"].min(0), o["shape"].max(0)
                o.update(size=hi - lo, pos=(lo + hi) / 2, narrow=_narrowest(o["shape"]), home=at.copy(), turned=turned.copy())
            elif np.abs(at - o["home"]).max() > 1e-3:
                shift = at - o["home"]
                for k in ("pos", "points", "shape"):
                    if o[k] is not None:
                        o[k] = o[k] + shift
                o["home"] = at.copy()

    def hand_camera(self):
        """(position, forward, up) of the camera in the palm, in robot terms: (right, forward, up) axes at
        the robot's centre. Worked out from the encoders."""
        return scara.camera(self.arm()["q"])

    def to_world(self, v, point=True):
        """(right, forward, up) from the robot -> simulator coordinates."""
        a = math.radians(self.yaw)
        return np.array([v[0] * math.cos(a) + v[1] * math.sin(a) + self.x * point,
                         -v[0] * math.sin(a) + v[1] * math.cos(a) + self.z * point, v[2]])

    def hand_image(self, window=(0.0, 0.0, 1.0, 1.0)) -> np.ndarray:
        """Gripper-camera picture, or a sharp close-up of part of it."""
        if self.on_photo:
            self.on_photo()
        pos, fwd, up = scara.camera(self.real_arm()["q"])          # (from where it really is)
        self._show()
        pos, fwd, up = self.to_world(pos), self.to_world(fwd, False), self.to_world(up, False)
        pic = self.camera.rgb_part(pos, fwd, up, window)
        if not self.camera_effects:
            return pic
        depth = self.camera.true_depth(pos, fwd, up)               # (only for what is out of focus: see camera_model)
        h, w = depth.shape
        depth = depth[int(window[1] * h):max(int(window[3] * h), int(window[1] * h) + 1),
                      int(window[0] * w):max(int(window[2] * w), int(window[0] * w) + 1)]
        depth = cv2.resize(depth, pic.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        return self._cams["hand"].picture(pic, self._fx_rng, window, depth, meter=tuple(window) == (0.0, 0.0, 1.0, 1.0))

    # Real cameras: lens, sensor and the camera's own processing (robot/camera_model.py). Only on what the robot's
    # cameras deliver, never on the pictures for people. `python -m robot.drills ... --clean-cameras` or NAV_CAMERA_FX=0
    # turns it off.
    camera_effects = os.getenv("NAV_CAMERA_FX", "1") != "0"

    def _real(self, pic, meter=True, window=(0.0, 0.0, 1.0, 1.0)) -> np.ndarray:
        """A head camera's picture as the camera would deliver it."""
        if not self.camera_effects:
            return pic
        return self._cams["head"].picture(pic, self._fx_rng, window, meter=meter)

    TOF_FOV, TOF_N = 45.0, 8

    def hand_tof(self) -> np.ndarray | None:
        """What a small time-of-flight sensor next to the gripper camera reads (a VL53L5CX, ~8x8 zones over 45
        degrees): metres along the viewing direction, [row from the top, column from the left], NaN = no echo.
        None = this robot has none. Only for robot/grasp.py; it never reaches GPT.

        Worked out from the true surfaces and then made as poor as the data sheet says: within 15 mm up to 20 cm
        and 4..11 % beyond (for 99 % of readings), worse on dark things. One zone is as wide as a tenth of its
        distance and blends what is in it; glass gives no echo. The arm's own fingers are in view, as they would be."""
        if not self.has_tof:
            return None
        n, k = self.TOF_N, 3                          # zones a side, rays a side per zone
        pos, fwd, up = (self.to_world(v, i == 0) for i, v in enumerate(scara.camera(self.real_arm()["q"])))
        right, t = np.cross(fwd, up), math.tan(math.radians(self.TOF_FOV / 2))
        s = ((np.arange(n * k) + 0.5) / (n * k) * 2 - 1) * t
        z, shine = np.full((n * k, n * k), np.nan), np.zeros((n * k, n * k))
        group, hit = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8), np.zeros(1, np.int32)
        for i, down in enumerate(s):
            for j, side in enumerate(s):
                ray = fwd + side * right - down * up
                far, hand = 0.0, int(self.m.geom("palm").bodyid[0])
                for _ in range(8):                    # through glass, and the clear coat on a mug, to what is behind
                    more = self._mj.mj_ray(self.m, self.d, pos + far * ray, ray, group, 1, hand, hit)
                    far += more
                    if more < 0 or not self._see_through[hit[0]]:
                        break
                    far += 0.0005
                if more < 0 or far < 0.01 or self._see_through[hit[0]]:
                    continue
                mat = self.m.geom_matid[hit[0]]
                bright = float(self.m.mat_rgba[mat][:3].mean()) if mat >= 0 else 0.5
                z[i, j], shine[i, j] = far, np.clip(bright, 0.05, 0.9)
        out = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                a = np.s_[i * k:(i + 1) * k, j * k:(j + 1) * k]
                d, b = z[a].ravel(), shine[a].ravel()
                ok = np.isfinite(d)
                if ok.sum() < 2:
                    continue
                d, b = d[ok], b[ok]
                echo = b / d ** 2                     # the strongest echo wins, blended with what is close to it
                with_ = np.abs(d[:, None] - d[None]) < 0.10
                best = with_[int((with_ @ echo).argmax())]
                if echo[best].sum() / k ** 2 < 0.03:  # too weak
                    continue
                m = float(np.average(d[best], weights=echo[best]))
                share = np.clip(0.015 + 0.02 * (0.5 - b[best].mean()), 0.012, 0.04)
                out[i, j] = max(m + self._tof_rng.normal(0.0, max(0.0055, share * m)), 0.01)
        return out

    # Three distance sensors low on the front of the base (VL53L5CX, 8x8 zones over 45 degrees each, ~$15): the head
    # cameras see no floor nearer than 1.6 m, and the depth model can't tell a potato from the floor. (right, forward,
    # up) in the robot's frame and yaw (degrees, + = left); 135 degrees ahead together. All three on one bracket at
    # the front, the one looking left a little to the right and the other way round, so that their fans cross: spread
    # round the rim (at 45 degrees), they left a gap 20 degrees off straight ahead where no egg was ever seen, near or
    # far. Tilted UP by half a zone: a
    # zone reports the closest thing in it, so the row looking just below level would see the floor 0.6 m ahead and
    # never the egg behind it; tilted, its lowest edge skims the floor up to 1.2 m. User decision 2026-12-17.
    FLOOR_TOF = [((0.0, 0.19, 0.06), 0.0), ((0.022, 0.188, 0.06), 45.0), ((-0.022, 0.188, 0.06), -45.0)]
    FLOOR_TOF_UP = 45.0 / 16                          # degrees
    FLOOR_RANGE = 2.0                                 # 8x8 zones indoors: about 2 m
    has_floor_tof = True

    def floor_ranges(self) -> list | None:
        """What the three low distance sensors read now: [(place (3,), zone directions (64, 3), metres (64,), half the
        width of a zone in radians)], in the robot's frame (right, forward, up); NaN = no echo. None = none fitted.

        A zone is a square cone 5.6 degrees wide and reports the CLOSEST thing in it (the sensor's "closest target"
        mode), within 5.5 mm or 5 % (data sheet, 99 % of readings); glass gives no echo, the robot's own parts are known
        and left out."""
        if not self.has_floor_tof:
            return None
        n, k = self.TOF_N, 3
        t = math.tan(math.radians(self.TOF_FOV / 2))
        s = ((np.arange(n * k) + 0.5) / (n * k) * 2 - 1) * t
        a = ((np.arange(n) + 0.5) / n * 2 - 1) * t
        p = math.radians(self.FLOOR_TOF_UP)
        group, out = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8), []
        for place, yaw in self.FLOOR_TOF:
            y = math.radians(yaw)
            ahead, right = np.array([-math.sin(y), math.cos(y), 0.0]), np.array([math.cos(y), math.sin(y), 0.0])
            fwd = math.cos(p) * ahead + math.sin(p) * np.array([0, 0, 1.0])
            up = np.cross(right, fwd)

            def cone(u):                              # rows from the top, columns from the left
                v = fwd + u[None, :, None] * right - u[:, None, None] * up
                return (v / np.linalg.norm(v, axis=-1, keepdims=True)).reshape(-1, 3)
            fine, zone = cone(s), cone(a)
            world = np.stack([self.to_world(v, False) for v in fine])
            dist, hit = np.zeros(len(fine)), np.zeros(len(fine), np.int32)
            self._mj.mj_multiRay(self.m, self.d, self.to_world(np.array(place)), world.reshape(-1), group, 1, -1, hit,
                                 dist, None, len(fine), self.FLOOR_RANGE)
            for r in np.flatnonzero((dist >= 0) & self._see_through[hit]):     # through glass and a mug's clear coat
                far, one = dist[r], np.zeros(1, np.int32)
                for _ in range(6):
                    more = self._mj.mj_ray(self.m, self.d, self.to_world(np.array(place)) + (far + 0.0005) * world[r],
                                           world[r], group, 1, -1, one)
                    far += 0.0005 + more
                    if more < 0 or not self._see_through[one[0]]:
                        break
                dist[r], hit[r] = (far, one[0]) if more >= 0 and far < self.FLOOR_RANGE else (-1.0, -1)
            dist[dist < 0] = np.nan
            d = dist.reshape(n, k, n, k).transpose(0, 2, 1, 3).reshape(n * n, k * k)
            near = np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1)
            near[~np.isfinite(near)] = np.nan
            near = near + self._tof_rng.normal(0.0, np.maximum(0.0055, 0.025 * np.nan_to_num(near)))
            out.append((np.array(place), zone, np.maximum(near, 0.01), math.atan(t / n)))
        return out

    def outside_view(self):
        """(position, forward, up) of an onlooker's camera that has a clear view of the robot."""
        look = self.to_world([0, 0.45, 1.0])
        if self._outside and np.linalg.norm(self._outside[0] - look) < 0.3:
            return self._outside[1]                            # hold the shot while the arm works
        group = np.array([g == VISUAL_GROUP for g in range(6)], np.uint8)
        hit, best = np.zeros(1, np.int32), None
        for v in ([1.0, -.5, 1.75], [-1.0, -.5, 1.75], [.8, .1, 1.8], [-.8, .1, 1.8], [.5, -1.0, 1.9]):
            eye = self.to_world(v)
            f = self._mj.mj_ray(self.m, self.d, look, eye - look, group, 1, -1, hit)
            clear = 1.0 if f < 0 else min(f, 1.0)
            if best is None or clear > best[0] + .05:
                best = (clear, look + (eye - look) * max(clear - .1, .3))
        fwd = (look - best[1]) / np.linalg.norm(look - best[1])
        right = np.cross(fwd, [0, 0, 1.0])
        up = np.cross(right / np.linalg.norm(right), fwd)
        self._outside = (look, (best[1], fwd, up))
        return self._outside[1]

    def outside_image(self) -> np.ndarray:
        """Third-person view of the robot for the video (no robot could take this picture)."""
        self._show()
        return self.camera.rgb(*self.outside_view())

    def _show(self):
        self._place_base()
        self._mj.mj_kinematics(self.m, self.d)
        self.camera.set_state(self.d.qpos.copy(), self.d.mocap_pos.copy(), self.d.mocap_quat.copy())

    def held(self, types, only=None) -> bool:
        """Referee: is an object of one of `types` really in the gripper and off its surface?
        `only`: just the object with this id."""
        fingers = {self.m.geom("left").id, self.m.geom("right").id}
        grip = self.to_world(scara.forward(self.real_arm()["q"])["grip"])
        for o in self.objects:
            if o["type"] not in types or (only and o["id"] != only) or np.linalg.norm(o["pos"] - grip) > 0.18:
                continue
            touching, other = set(), False
            for k in range(self.d.ncon):
                g = {int(v) for v in self.d.contact[k].geom}
                mine = [v for v in g if self._geom_root[v] == o["root"]]
                if len(mine) == 1:
                    rest = (g - set(mine)).pop()
                    touching |= {rest} & fingers
                    other |= self.m.body_rootid[self.m.geom_bodyid[rest]] != self.m.body("base").id
            if touching == fingers and not other:
                return True
        return False

    def _event(self, ok, ret=None):
        self._show()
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
            frame=self._real(self.camera.rgb(eye, fwd, up)),
            depth_frame=self.camera.true_depth(eye, fwd, up) if self.want_depth else None,
            metadata={"lastActionSuccess": ok, "actionReturn": ret, "fov": float(self.fov),
                      "objects": objs, "sceneName": self.scene,
                      "agent": {"position": {"x": self.x, "y": BODY_HEIGHT, "z": self.z},
                                "rotation": {"x": 0.0, "y": self.yaw, "z": 0.0},
                                "cameraHorizon": self.horizon}})
        return self.last_event

    def stop(self):
        self.camera.close()
