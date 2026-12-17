"""Tests of one subsystem at a time, without GPT (so they cost nothing): can it GRAB this thing, can it
DRIVE there? The simulator plays GPT's part (it hands over the one box) and the referee; the robot in
between is the real one, with depth from the depth model only.

    python -m robot.drills grab  FloorPlan10 FloorPlan1 --starts 2 [--only Mug,Cup]
    python -m robot.drills drive FloorPlan10 --starts 10

The app runs the same drills with pictures (see gui/session.py).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

RETRY = {"n": 1}                                      # fresh starts after a failed grab
REAL = {"on": None}                                   # --real: drifting position, loose joints
GPT = {"brain": None}                                 # --gpt: the real GPT boxes the target in the close-ups
CHECKS = {"keep": None, "held": False, "close": True}                               # --keep-checks: folder for the pictures of what the hand holds
LOOK = {"around": True}                               # turn left and right before the grab (the app has a map by then)
ARGS = dict(depth="neural", depth_scale="ground", localize=False, odom_noise=0.03, vo=False, smooth=False,
            substeps=1)
ARRIVED = 0.30                                        # m from the goal that still counts as there


def _facing(at, to) -> float:
    return math.degrees(math.atan2(to[0] - at[0], to[1] - at[1])) % 360


def _object(c, oid):
    return next(o for o in c.objects if o["id"] == oid)


def box_of(c, oid, rng=None):
    """What GPT would hand over: a tight box around the object in the camera's current picture (with
    GPT-like wobble if `rng` is given); None if it isn't in the picture."""
    o = _object(c, oid)
    eye, fwd, up = c._axes()
    seen = [p for p in o["points"] if c._sees({**o, "points": p[None]}, eye, fwd, up)]
    if len(seen) < 4:
        return None
    v = np.array(seen) - eye                          # (like GPT, box only what can be seen of it)
    z, right = v @ fwd, np.cross(fwd, up)
    if z.min() < 0.1:
        return None
    x, y = 0.5 + v @ right / z / 2, 0.5 - v @ up / z / 2
    box = np.array([x.min(), y.min(), x.max(), y.max()])
    if rng is not None:
        box = box + rng.normal(0, 0.0015, 4)
    return [float(q) for q in box] if box.min() > 0 and box.max() < 1 else None


def box_in_hand(c, oid, window, rng):
    """What GPT would say about a close-up (`window` of the hand camera's real picture): the target's box in it, or
    None if it is not in it."""
    from robot import arm
    o = _object(c, oid)
    pos, fwd, up = arm.camera(c.real_arm()["q"])
    eye, fwd, up = c.to_world(pos), c.to_world(fwd, False), c.to_world(up, False)
    seen = [p for p in o["points"] if c._sees({**o, "points": p[None]}, eye, fwd, up)]
    if len(seen) < 4:
        return None
    v = np.array(seen) - eye
    z = v @ fwd
    x, y = 0.5 + v @ np.cross(fwd, up) / z / 2, 0.5 - v @ up / z / 2
    x0, y0, x1, y1 = window
    box = np.array([(x.min() - x0) / (x1 - x0), (y.min() - y0) / (y1 - y0), (x.max() - x0) / (x1 - x0),
                    (y.max() - y0) / (y1 - y0)]) + rng.normal(0, 0.01, 4)      # (a box drawn by GPT is a bit off)
    mid = (box[:2] + box[2:]) / 2
    return [float(q) for q in np.clip(box, 0, 1)] if (mid > 0).all() and (mid < 1).all() else None


def true_space(c, oid):
    """Referee: the 3D map the robot would have if it could see everything perfectly."""
    from robot.mujoco_render import VISUAL_GROUP
    from robot.space import Space
    o, m, d = _object(c, oid), c.m, c.d
    space = Space(o["pos"])
    lo, hi = space.origin, space.origin + np.array(space.shape) * space.RES
    mine = m.body_rootid[m.geom_bodyid] == m.body("base").id
    rng = np.random.default_rng(0)
    for g in np.flatnonzero((m.geom_group == VISUAL_GROUP) & ~mine & (c._geom_root != o["root"])):
        if m.geom_type[g] != c._mj.mjtGeom.mjGEOM_MESH:
            continue
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T \
            + d.geom_xpos[g]
        if (v.max(0) < lo).any() or (v.min(0) > hi).any():
            continue
        t = v[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]]
        t = t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)]
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        n = np.minimum((area / 0.009 ** 2).astype(int) + 1, 100000)
        t = np.repeat(t, n, axis=0)
        u, w = rng.random((2, len(t)))
        u, w = np.where(u + w > 1, 1 - u, u)[:, None], np.where(u + w > 1, 1 - w, w)[:, None]
        p = t[:, 0] + u * (t[:, 1] - t[:, 0]) + w * (t[:, 2] - t[:, 0])
        i = np.floor((p - lo) / space.RES).astype(int)
        i = i[((i >= 0) & (i < space.shape)).all(1)]
        space.solid[i[:, 0], i[:, 1], i[:, 2]] = True
    space.weight += 1e-6                              # all of it is known, also where it is empty
    space.sum += 1e-6
    return space


def true_thing(c, oid):
    """Referee: the object's real place, size and direction."""
    from robot.stand import Thing
    o = _object(c, oid)
    flat = o["points"][:, :2] - o["points"][:, :2].mean(0)
    turns = np.radians(np.arange(0, 180, 5))
    spans = np.ptp(flat @ np.stack([np.cos(turns), np.sin(turns)]), axis=0)
    k = int(spans.argmax())
    return Thing(o["pos"].copy(), float(o["narrow"]), float(o["size"][2]), float(turns[k]), float(spans[k]))


def possible(c, oid):
    """Referee: every spot from which the arm really can pick the object up (a robot/stand.py Stance)."""
    from robot.stand import search
    free, space, thing = c._free_cells(), true_space(c, oid), true_thing(c, oid)
    space.around(thing)
    return search(space, thing,
                  lambda x, y: 0.0 if (round(x / 0.1), round(y / 0.1)) in free else math.inf)


def _knows_around(grid, x, z, radius=1.5, share=0.6) -> bool:
    """Does the robot's map already say, for most of the floor around (x, z), whether it is free or not?"""
    if grid.origin is None:
        return False
    col, row = grid.world_to_cell(x, z)
    r = int(radius / grid.res)
    p = grid.prob()[max(0, row - r):row + r + 1, max(0, col - r):col + r + 1]
    return bool(p.size) and float(np.mean(np.abs(p - 0.5) > 0.15)) >= share


def _robot(c, watch, log, fold=False, grid=None):
    from agent import build_robot, show_live
    if watch:
        watch.placed()
    seed = round(1000 * abs(c.x) + 10 * abs(c.z))     # (other errors in every test, the same ones every time)
    c.loosen(seed if REAL["on"] in ("both", "arm") else None)
    sensor, grid, rec, follower = build_robot(c, NS(**{**ARGS, "grid": grid,
                                                       "localize": {"seed": seed} if REAL["on"] in ("both", "drift") else False}))
    rec.keep = False
    dbg = {"status": "looking around", "goal": None}
    if watch:
        watch.agent = NS(dbg=dbg, claim=None)
        show_live(watch, sensor, grid, rec, follower)
    rec.capture(c)
    if fold:                                          # (somebody may have left the arm out: fold it, seeing what is around)
        from robot.grasp import Grabber
        grid.update(sensor.read())
        Grabber(c, sensor, follower, rec, dbg=dbg, log=log)._stow()
    around = LOOK["around"] and not _knows_around(grid, c.x, c.z)                 # (its map may know it already)
    for action in ("RotateLeft", "RotateRight", "RotateRight", "RotateLeft") if around else ():  # what's around?
        rec.step(c, action, degrees=90)
        f = sensor.read()
        grid.update(f)
        grid.update(f)
    return sensor, grid, rec, follower, dbg


def _tilt_at(c, sensor, rec, place) -> None:
    """Tilt the head at what was pointed at (from the headset, or GPT's pin): something low or on the floor is not in
    the picture of a level head. Only with Grabber.LOOK_AT; it rests level again before it drives on (robot/grasp.py)."""
    from robot.grasp import Grabber
    if Grabber.LOOK_AT:
        Grabber.tilt_towards(c, sensor, rec, place)


def _where_it_sees(c, oid, follower, rec, sensor, grid, seed, log):
    """Somebody has pointed at the object (from the headset): go to where it is in plain view, not too far. Its box, or
    None. Uses only the place that was pointed at and the robot's own map."""
    been = []
    for near in (None, 1.7, 1.3, 2.2, 1.7):
        if near is not None:
            log("  can't see it from here; going to where I can")
            x, z, _ = sensor.pose_now()
            been.append((x, z))
            follower.goto(tuple(_object(c, oid)["pos"][:2]), max_actions=60, log=False, beside=(0.8, 2.8, near),
                          avoid=been[1:])
        x, z, yaw = sensor.pose_now()
        turn = (_facing((x, z), _object(c, oid)["pos"]) - yaw + 180) % 360 - 180
        rec.step(c, "RotateRight" if turn > 0 else "RotateLeft", degrees=abs(turn))
        _tilt_at(c, sensor, rec, _object(c, oid)["pos"])
        grid.update(sensor.read())
        box = box_of(c, oid, np.random.default_rng(seed))
        if box is not None and math.dist(sensor.pose_now()[:2], _object(c, oid)["pos"][:2]) < 3.3:
            return box
    return None


def grab(c, oid, start=None, watch=None, log=print, seed=0, grid=None) -> dict:
    """From `start` (x, z): turn to the object, get its box, and let the grabber do the rest. Without `start`: from
    where the robot is now, with everything left as it is. `grid`: the map it already has (robot/keeper.py)."""
    from robot.grasp import Grabber, pick_up
    from robot.stand import to_map, to_robot
    t0 = time.time()
    o = _object(c, oid)
    here = start is None
    if here:
        start = (c.x, c.z)
    else:
        c.reset(start=(*start[:2], _facing(start, o["pos"])))
    kind, distance = o["type"], math.dist(start[:2], o["pos"][:2])
    sensor, grid, rec, follower, dbg = _robot(c, watch, log, fold=here, grid=grid)
    out = {"test": "grab", "what": kind, "id": oid, "start": [float(v) for v in start[:2]],
           "goal": [float(v) for v in o["pos"][:2]], "distance": round(distance, 2)}
    if here:
        dbg.update(status="going to where it can see it", goal=tuple(float(v) for v in o["pos"][:2]))
        box = _where_it_sees(c, oid, follower, rec, sensor, grid, seed, log)
    else:
        box = box_of(c, oid, np.random.default_rng(seed))
    if box is None:
        return {**out, "ok": False, "why": "found no place from which it can see it" if here else "not in view from there",
                "seconds": round(time.time() - t0)}
    if watch:
        watch.agent.claim = {"box": box}
    aims, truth, g = [], {}, None
    step = rec.step

    def counted(ctrl, action, **kw):                  # how much does it turn, and for what?
        if action.startswith("Rotate"):
            f, names = sys._getframe(1), []
            while f is not None and f.f_code.co_name != "pick_up":
                names.append(f.f_code.co_name)
                f = f.f_back
            what = next((n for n in names if n in ("_go", "_approach", "_explore", "_settle", "step_back", "_look_down")), "grab")
            what += "/driving" if "goto" in names else "/facing"
            out.setdefault("turned", {}).setdefault(what, []).append(round(kw.get("degrees", 30.0)))
        from robot.arm import STOWED
        arm_out = np.abs(c.real_arm()["q"] - STOWED).max() > 0.05
        before = {o["id"]: o["pos"].copy() for o in c.objects} if arm_out else {}
        e = step(ctrl, action, **kw)
        if arm_out:                                   # referee: what did the arm hit on the way?
            out["arm_out"] = out.get("arm_out", 0) + 1
            for o in c.objects:
                moved = 100 * float(np.linalg.norm(o["pos"] - before[o["id"]]))
                if moved > 1 and not c.held({kind}, only=oid):
                    log(f"    (turning with the arm out, it knocked the {o['type']} {moved:.1f} cm)")
                    out.setdefault("knocked", []).append([f"turning, {o['type']}", round(moved, 1)])
        return e
    rec.step = counted

    def really(at):                                   # referee: could it stand there, could the arm do it?
        from robot.stand import grasps, ways
        if not truth:
            truth["space"], truth["thing"] = true_space(c, oid), true_thing(c, oid)
            truth["space"].around(truth["thing"])
        return c._clear(at[0], at[1]), len(ways(truth["space"], truth["thing"], grasps(truth["thing"]), at))

    def new_grabber():
        """With the referee looking over its shoulder."""
        nonlocal g
        g = Grabber(c, sensor, follower, rec, dbg=dbg, log=log)
        take, measure, outline, go = g._take, g._measure, g._trace_outline, g._go

        def off():                                        # referee: how far from the truth?
            # As seen from the robot: that it is mistaken about where it stands itself does not matter to the arm.
            return to_map(to_robot(g.target.p, sensor.pose_now()), (c.x, c.z, c.yaw)) - _object(c, oid)["pos"]

        def watched_measure(*a, **k):
            ok = measure(*a, **k)
            if ok:
                log(f"    (really off by {100 * np.linalg.norm(off()):.1f} cm)")
            return ok

        def watched_outline():
            had = g.outline
            outline()
            if g.outline is not None and g.outline is not had:
                log(f"    (really off by {100 * np.linalg.norm(off()):.1f} cm)")

        def watched_take(*a, **k):
            d = off()
            if REAL["on"] in ("both", "drift"):
                x, z, yaw = sensor.pose_now()
                log(f"    (its idea of where it stands is off by {100 * math.dist((x, z), (c.x, c.z)):.1f} cm, "
                    f"{abs((yaw - c.yaw + 180) % 360 - 180):.1f} degrees)")
            s, w = math.sin(math.radians(c.yaw)), math.cos(math.radians(c.yaw))
            aims.append({"right": round(100 * float(d[0] * w - d[1] * s), 1), "deep": round(100 * float(d[0] * s + d[1] * w), 1),
                         "high": round(100 * float(d[2]), 1), "away": round(100 * g._away())})
            return take(*a, **k)

        def watched_go(at):
            stand, arm_ways = really(at)
            go(at)
            here = (c.x, c.z, _facing((c.x, c.z), _object(c, oid)["pos"]))
            note = {"stand": bool(stand), "arm": arm_ways, "short": round(math.dist((c.x, c.z), at[:2]), 2),
                    "arm_here": max(really((*here[:2], here[2] + t))[1] for t in (0, 30, -30, 60, -60))}   # (it may turn)
            out.setdefault("choices", []).append(note)
            log(f"    (chosen spot: the robot {'CAN' if stand else 'CANNOT'} stand there, the arm really has {arm_ways} ways; "
                f"ended {note['short']:.2f} m from it, {note['arm_here']} ways from there)")
        run = g._run

        def watched_run(path, times, status=None, **k):   # referee: does the arm knock it about?
            before = _object(c, oid)["pos"].copy()
            r = run(path, times, status, **k)
            if not c.held({kind}, only=oid):
                moved = 100 * float(np.linalg.norm(_object(c, oid)["pos"] - before))
                if moved > 1:
                    doing = status or dbg.get("status")
                    log(f"    (the arm knocked it {moved:.1f} cm while: {doing})")
                    out.setdefault("knocked", []).append([doing, round(moved, 1)])
            return r
        g._go, g._run = watched_go, watched_run
        g._take, g._measure, g._trace_outline = watched_take, watched_measure, watched_outline
        return g

    def look():                                       # what GPT would say, asked once more
        truth.clear()                                 # (it may have been pushed)
        return box_of(c, oid, np.random.default_rng(seed + 1))
    def check(pics):                                  # what GPT would say about the pictures of the hand
        ok = c.held({kind}, only=oid)
        out["checks"] = out.get("checks", []) + [ok]
        if CHECKS["keep"]:
            from PIL import Image
            for i, pic in enumerate(pics):
                Image.fromarray(pic).save(f"{CHECKS['keep']}/{c.scene}_{kind}_{start[0]:+.1f}{start[1]:+.1f}_{len(out['checks'])}"
                                          f"{'_hand' if i == 0 else '_head'}_{'yes' if ok else 'NO'}.jpg")
        return ok
    close_rng = np.random.default_rng(seed + 2)

    def look_close(pic, window, chosen):                      # what GPT would say about the close-up
        b = box_in_hand(c, oid, window, close_rng)
        if GPT["brain"]:                              # ask the real one instead
            r = GPT["brain"].find_close(kind, pic, chosen)
            log(f"    (close look, GPT: {r.get('seen')} -> {r['box']}; really {b})")
            b = r["box"]
        out["close"] = out.get("close", []) + [b is not None]
        if CHECKS["keep"]:
            from PIL import Image
            Image.fromarray(pic).save(f"{CHECKS['keep']}/{c.scene}_{kind}_{start[0]:+.1f}{start[1]:+.1f}_close"
                                      f"{len(out['close'])}_{'yes' if b else 'NO'}.jpg")
        return b
    got = pick_up(new_grabber, box, look, again=RETRY["n"], check=check if CHECKS["held"] else None,
                  look_close=look_close if CHECKS["close"] else None,
                  find_lost=lambda pic, window, chosen: box_in_hand(c, oid, window, close_rng))
    out["tries"] = got.get("tries", 1)
    out["aims"] = aims
    ok = c.held({kind}, only=oid)
    if here and not ok:
        g._stow()
    if watch:
        watch.grabber = g if ok else None             # (it knows how to put the thing back)
    if not ok and g.target is not None and g.target.p is not None:
        out["off_cm"] = round(100 * float(np.linalg.norm(g.target.p[:2] - _object(c, oid)["pos"][:2])), 1)
    why = got["why"] if ok == got["grasped"] else f"it says: {got['why']}, but it is " + \
        ("in" if ok else "not in") + " the gripper"
    return {**out, "ok": ok, "why": why, "walked": round(rec.path_len, 1), "seconds": round(time.time() - t0)}


def drive(c, start, goal, watch=None, log=print) -> dict:
    """From `start` (x, z, yaw) to the spot `goal` on a floor it has never seen before."""
    t0 = time.time()
    c.reset(start=start)
    way = c._path_to(goal)
    shortest = sum(math.dist(a, b) for a, b in zip(way, way[1:]))
    sensor, grid, rec, follower, dbg = _robot(c, watch, log)
    bumps = 0
    step = rec.step

    def counted(ctrl, action, **kw):
        nonlocal bumps
        e = step(ctrl, action, **kw)
        bumps += action == "MoveAhead" and not e.metadata["lastActionSuccess"]
        return e
    rec.step = counted
    dbg.update(status="driving there", goal=tuple(goal))
    res = follower.goto(tuple(goal), max_actions=120, log=False, arrive_m=0.2, floor=True)
    off = math.dist((c.x, c.z), goal)
    ok = off <= ARRIVED
    log(f"  {res['status']}: {off:.2f} m from the goal, walked {rec.path_len:.1f} m, bumped {bumps}x")
    why = {"arrived": "arrived", "no_path": "found no way there", "stuck": "kept bumping into something",
           "timeout": "took too many steps"}[res["status"]] + ("" if ok else f", {off:.1f} m short")
    return {"test": "drive", "what": "drive", "start": [float(v) for v in start], "goal": [float(v) for v in goal],
            "ok": ok, "why": why, "off_cm": round(off * 100), "walked": round(rec.path_len, 1),
            "shortest": round(shortest, 1), "bumps": bumps, "seconds": round(time.time() - t0)}


# --- batches -------------------------------------------------------------------------------------
def grab_plan(c, starts=2, only=None, seed=0):
    """[(object id, (x, z))]: every small thing that is in plain view and within the arm's reach from
    somewhere, from several starting spots."""
    rng, jobs = random.Random(seed), []
    c.reset()
    for t in c.targets():
        if not (t["can_grab"] and t["in_sight"]) or (only and t["type"] not in only):
            continue
        if len(possible(c, t["id"]).options) < 2:     # out of reach for this arm from everywhere
            continue
        spots = c.view_spots(t["id"], 1.2, 3.2)
        rng.shuffle(spots)
        picked = []
        for i, j in spots:                            # spread out, to see it from different sides
            p = (i * 0.1, j * 0.1)
            if all(math.dist(p, q) > 0.8 for q in picked):
                picked.append(p)
            if len(picked) == starts:
                break
        jobs += [(t["id"], p) for p in picked]
    return jobs


FLOOR_KINDS = {"Mug", "Apple", "Potato", "Tomato", "Egg", "Cup", "SaltShaker", "PepperShaker", "SoapBottle", "Lettuce",
               "Bread"}


def floor_plan(c, room, per=3, seed=7):
    """[(object id, (x, z), (put x, put z))]: `per` small things, each put on open floor in turn, with a start
    1.9-2.6 m away from which the head camera sees it. Run each with `put_down` first."""
    rng, jobs = np.random.default_rng(seed), []
    free = sorted(c._free_cells())
    things = [o for o in c.objects if o["type"] in FLOOR_KINDS]
    rng.shuffle(things)
    for o in things:
        if len(jobs) >= per:
            break
        put = put_down(c, room, o["id"], rng, free)
        o = _object(c, o["id"])
        if put is None or o["pos"][2] > 0.15:             # (it has to lie on the floor)
            continue
        starts = [np.array(f) * 0.1 for f in free if 1.9 < math.dist(np.array(f) * 0.1, o["pos"][:2]) < 2.6]
        rng.shuffle(starts)
        for s in starts[:25]:
            c.reset(start=(*s, _facing(s, o["pos"])))
            if box_of(c, o["id"]) is not None:
                jobs.append((o["id"], tuple(float(v) for v in s), put))
                break
    return jobs


def put_down(c, room, oid, rng=None, free=None, at=None):
    """The room as it was, but with this thing on the floor (at `at`, else on a random free spot). -> (x, z) or None."""
    free = free if free is not None else sorted(c._free_cells())
    for _ in range(30 if at is None else 1):
        c.layout = None
        c.reset(room)
        d = at if at is not None else np.array(free[rng.integers(len(free))]) * 0.1
        if c._change({"id": oid, "x": float(d[0]), "z": float(d[1])}) == "done":
            return float(d[0]), float(d[1])
    return None


def clutter(c, room, start, goal, n, seed=0) -> list:
    """Put `n` small things (FLOOR_KINDS) on the floor along the shortest way from `start` to `goal`, at least 0.8 m
    from both ends. -> [(type, (x, z))] where they ended up."""
    rng = np.random.default_rng(seed)
    c.layout = None
    c.reset(room)
    c.x, c.z = start[:2]
    way = c._path_to(goal)
    steps = np.cumsum([0.0] + [math.dist(a, b) for a, b in zip(way, way[1:])])
    if steps[-1] < 1.8:
        return []
    things = [o for o in c.objects if o["type"] in FLOOR_KINDS]
    rng.shuffle(things)
    put = []
    for at in np.linspace(0.8, steps[-1] - 0.8, n):
        k = int(np.searchsorted(steps, at))
        p = np.array(way[min(k, len(way) - 1)]) + rng.normal(0, 0.05, 2)
        while things:
            o = things.pop()
            if c._change({"id": o["id"], "x": float(p[0]), "z": float(p[1])}) == "done" and _object(c, o["id"])["pos"][2] < 0.15:
                put.append((o["type"], tuple(round(float(v), 2) for v in _object(c, o["id"])["pos"][:2])))
                break
    return put


def drive_plan(c, starts=10, seed=0):
    """[((x, z, yaw), (x, z))]: pairs of spots at least 2.5 m of walking apart."""
    rng, jobs = random.Random(seed), []
    c.reset()
    free = c._free_cells()
    roomy = [q for q in sorted(free) if all((q[0] + a, q[1] + b) in free for a in (-1, 0, 1) for b in (-1, 0, 1))]
    for _ in range(60 * starts):
        a, b = ((i * 0.1, j * 0.1) for i, j in rng.sample(roomy, 2))
        c.x, c.z = a
        way = c._path_to(b)
        if sum(math.dist(p, q) for p, q in zip(way, way[1:])) >= 2.5:
            jobs.append(((*a, float(rng.choice((0, 90, 180, 270)))), b))
        if len(jobs) == starts:
            break
    return jobs


def main() -> None:
    import argparse
    from robot.mujoco_sim import MujocoController
    ap = argparse.ArgumentParser(description="Test grabbing or driving alone, without GPT. floor: small things put "
                                 "down on open floor, picked up from 1.9-2.6 m away (--starts of them per room)")
    ap.add_argument("what", choices=["grab", "drive", "floor"])
    ap.add_argument("rooms", nargs="+")
    ap.add_argument("--starts", type=int, default=None, help="per room: starts per thing (grab, 2), drives (2), "
                    "things (floor, 3)")
    ap.add_argument("--only", default=None, help="grab: just these types, e.g. Mug,Cup")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", help="grab: a file with [room, object id, start] to run instead, e.g. eval/grab_cases.json: "
                                    "the same list for every version, whatever the referee now thinks is possible")
    ap.add_argument("--real", nargs="?", const="both", choices=["both", "drift", "arm"],
                    help="like real hardware: the robot knows its place only from wheel encoders and a gyro (drift), "
                         "and the arm's joints have some play (arm)")
    ap.add_argument("--once", action="store_true", help="no second try after a failed grab")
    ap.add_argument("--gpt", action="store_true", help="the real GPT looks at the close-ups, not the simulator "
                    "(costs a few cents; needs OPENAI_API_KEY)")
    ap.add_argument("--no-close-look", action="store_true", help="grab without the close look just before")
    ap.add_argument("--check-held", action="store_true", help="after lifting, the simulator says if it is the right thing")
    ap.add_argument("--keep-checks", metavar="DIR", help="save the pictures of what the hand holds")
    ap.add_argument("--no-look-around", action="store_true", help="no turning left and right before the grab")
    ap.add_argument("--trust-head", type=float, default=None, help="metres: see Grabber.TRUST_HEAD")
    ap.add_argument("--one-eye", action="store_true", help="only one camera on the head")
    ap.add_argument("--arm-from", type=float, default=None, help="metres: from farther away the arm stays folded")
    ap.add_argument("--landmark", action="store_true", help="correct the robot's position by the target")
    ap.add_argument("--tof", action="store_true", help="put a time-of-flight distance sensor in the hand")
    ap.add_argument("--tilt", type=float, default=None, help="degrees down: where the head rests (MujocoController.HEAD_TILT)")
    ap.add_argument("--level", action="store_true", help="never tilt the head at the target (Grabber.LOOK_AT off)")
    ap.add_argument("--clutter", type=int, default=0, help="drive: put this many small things on the floor in the way")
    ap.add_argument("--no-floor-sensors", action="store_true", help="without the low distance sensors on the base")
    ap.add_argument("--clean-cameras", action="store_true", help="perfect pictures, without lens, sensor and processing "
                    "(robot/camera_model.py)")
    ap.add_argument("-v", action="store_true", help="print what the robot says (for failures)")
    args = ap.parse_args()
    c, done = None, []
    REAL["on"], RETRY["n"] = args.real, 0 if args.once else 1
    LOOK["around"] = not args.no_look_around
    CHECKS["keep"], CHECKS["held"], CHECKS["close"] = args.keep_checks, args.check_held, not args.no_close_look
    if args.gpt:
        from robot.brain import VisionBrain
        GPT["brain"] = VisionBrain(model="gpt-6-luna")
    MujocoController.has_tof = args.tof
    if args.one_eye:
        MujocoController.HEAD_PAIR = 0
    if args.tilt is not None:
        MujocoController.HEAD_TILT = args.tilt
    MujocoController.has_floor_tof = not args.no_floor_sensors
    MujocoController.camera_effects = not args.clean_cameras
    from robot.grasp import Grabber
    Grabber.LANDMARK = args.landmark
    Grabber.LOOK_AT = not args.level
    Grabber.TRUST_HEAD = args.trust_head if args.trust_head is not None else Grabber.TRUST_HEAD
    Grabber.ARM_FROM = args.arm_from or Grabber.ARM_FROM
    for room in args.rooms:
        if c is None:
            c = MujocoController(room, 640, 640)
        else:
            c.reset(room)
        only = set(args.only.split(",")) if args.only else None
        jobs = [(oid, tuple(at)) for r, oid, at in json.load(open(args.cases)) if r == room] if args.cases else \
            grab_plan(c, args.starts or 2, only, args.seed) if args.what == "grab" else \
            floor_plan(c, room, args.starts or 3, 7 + args.seed) if args.what == "floor" else \
            drive_plan(c, args.starts or 2, args.seed)
        for k, job in enumerate(jobs):
            said = []
            if args.what == "floor":                      # (put it down again: the last job moved it elsewhere)
                put_down(c, room, job[0], at=job[2])
                job = job[:2]
            put = clutter(c, room, *job, args.clutter, seed=args.seed + k) if args.what == "drive" and args.clutter else []
            try:
                r = (drive if args.what == "drive" else grab)(c, *job, log=said.append)
            except Exception as e:
                r = {"ok": False, "what": args.what, "why": f"CRASHED {type(e).__name__}: {e}", "seconds": 0}
            done.append(r)
            extra = f"{r['distance']:.1f} m" if "distance" in r else \
                f"{r.get('walked')} m walked, {r.get('shortest')} m shortest, {r.get('bumps')} bumps"
            off = f", position off by {r['off_cm']} cm" if args.what != "drive" and "off_cm" in r else ""
            off += f" <turned {sum(map(sum, r['turned'].values()))} degrees>" if r.get("turned") else ""
            off += "".join(f" <knocked {cm:.0f} cm: {what}>" for what, cm in r.get("knocked", []))
            off += f" [in the way: {', '.join(t for t, _ in put)}]" if put else ""
            off += "".join(f" [{a['right']:+.0f} right {a['deep']:+.0f} deep {a['high']:+.0f} high at {a['away']}]"
                           for a in r.get("aims", []))
            print(f"{room:12s} {r['what']:13s} {'OK ' if r['ok'] else 'no '} {extra}  {r['why']}{off}  "
                  f"({r['seconds']} s) {tuple(round(v, 1) for v in job[1])}", flush=True)
            if args.v and not r["ok"]:
                print("\n".join(f"        {line.strip()}" for line in said), flush=True)
    n = sum(r["ok"] for r in done)
    print(f"{args.what}: {n} of {len(done)} ({n / max(len(done), 1):.0%})")
    for kind in sorted({r["what"] for r in done}):
        mine = [r["ok"] for r in done if r["what"] == kind]
        print(f"   {kind:14s} {sum(mine)} of {len(mine)}")
    c.stop()


if __name__ == "__main__":
    main()
