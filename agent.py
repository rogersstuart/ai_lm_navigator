"""Stage 4: the full object-goal navigation agent.

Default (--brain vision): GPT is shown the camera frames plus a top-down map built from depth, and
picks every action (robot/brain.py). The stack under it stays honest: depth (neural) -> occupancy
map, A* + pure pursuit to drive, EKF odometry for pose.

    python agent.py --scene FloorPlan10 --target Mug --debug --video run.mp4 --trace run.jsonl
    # add drifting odometry instead of the simulator's exact position:
    python agent.py --scene FloorPlan10 --target Mug --localize

Depth always comes from the depth model (--depth neural); simulator depth is refused for GPT.
Runs in AI2-THOR, or locally in MuJoCo (--sim; automatic on ARM machines, see setup_local.sh).

--brain ranker is the older pipeline (per-frame detector + text-only landmark ranking + scripted
search), kept for comparison; --objects applies only to it.

Setup: setup_local.sh (local) or run_colab.ipynb cells 1-2; OPENAI_API_KEY set.
"""

from __future__ import annotations

import math
import os

import numpy as np

from robot.brain import VisionAgent, VisionBrain
from robot.controller import Follower
from robot.grasp import Grabber, pick_up
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.navigator import Navigator
from robot.perception import surface_mask
from robot.planner import Planner
from robot.poi import PoiAgent, PoiBrain
from robot.policy import LLMPolicy
from robot.searcher import Searcher
from robot.runner import (Recorder, add_brain_arg, add_goal_arg, add_depth_arg, add_localize_arg, add_objects_arg,
                          build_controller, common_parser, make_depth_source, make_localizer,
                          make_object_source, save_video)
from robot.sensors import ThorSensorSource
from robot.targets import accepted_types


def _shortest_len(c, target, start):
    """Geodesic shortest-path length from `start` to the nearest `target` object (best-effort;
    falls back to straight-line if THOR's path query is unavailable)."""
    objs = [o for o in c.last_event.metadata["objects"] if o["objectType"] in accepted_types(target)]
    if not objs:
        return None
    obj = min(objs, key=lambda o: o["distance"])
    try:
        e = c.step(action="GetShortestPathToObject", objectId=obj["objectId"])
        ar = e.metadata.get("actionReturn")
        corners = ar.get("corners") if isinstance(ar, dict) else ar
        if e.metadata.get("lastActionSuccess") and corners and len(corners) >= 2:
            return sum(math.dist((corners[i]["x"], corners[i]["z"]),
                                 (corners[i + 1]["x"], corners[i + 1]["z"]))
                       for i in range(len(corners) - 1))
    except Exception:
        pass
    op = obj["position"]
    return math.dist(start, (op["x"], op["z"]))


def _truly_reached(c, types) -> bool:
    """Simulator referee (never shown to the robot): is one of `types` visible within 1.5 m?"""
    return any(o["objectType"] in types and o["visible"] and o["distance"] < 1.5
               for o in c.last_event.metadata["objects"])


def _pointed_at(c, point, cam_height=1.576) -> str | None:
    """Referee for "identified": the type of the object this point of the current picture lies on.
    Where several are close together (an apple beside a tomato) it is the one whose centre is
    nearest to the point. Uses the simulator's own positions; robot and GPT never see the answer."""
    m = c.last_event.metadata
    ag, fov = m["agent"], math.radians(m.get("fov", 90.0))
    t, yaw = math.tan(fov / 2), math.radians(ag["rotation"]["y"])
    right, down = (point[0] - 0.5) * 2 * t, (point[1] - 0.5) * 2 * t
    ray = np.array([math.sin(yaw) + right * math.cos(yaw), -down, math.cos(yaw) - right * math.sin(yaw)])
    eye = np.array([ag["position"]["x"], cam_height, ag["position"]["z"]])
    best, best_off = None, math.inf
    for o in m["objects"]:
        mid = np.array([o["position"][k] for k in "xyz"]) - eye
        size = np.array([o["axisAlignedBoundingBox"]["size"][k] for k in "xyz"])
        if size.max() > 2.5 or mid @ ray <= 0:        # walls, counters, the room itself
            continue
        half = size / 2 + 0.02 + 0.02 * np.linalg.norm(mid)            # ~1 deg of slack
        with np.errstate(divide="ignore"):
            a, b = (mid - half) / ray, (mid + half) / ray
        if np.maximum(a, b).min() < max(np.minimum(a, b).max(), 0):
            continue                                  # the ray misses it
        off = np.linalg.norm(np.cross(ray / np.linalg.norm(ray), mid)) / np.linalg.norm(mid)
        if off < best_off:
            best, best_off = o["objectType"], off
    return best


def _judge(result, c, target, claim=None) -> None:
    """success = really there, synonyms allowed (a cup for a mug); exact = the literal type."""
    if result["reason"] == "identified":
        result["really"] = _pointed_at(c, claim["point"])
        result["success"] = result["really"] in accepted_types(target)
        result["exact"] = result["really"] == target
        return
    result["success"] = result["claimed"] and _truly_reached(c, accepted_types(target))
    result["exact"] = result["claimed"] and _truly_reached(c, {target})


def _score(result, recorder, shortest):
    """Add path length and SPL to a finished episode's result."""
    path_len = recorder.path_len
    spl = 0.0
    if result["success"] and shortest:
        spl = shortest / max(shortest, path_len) if path_len > 0 else 1.0
    result.update(path_len=round(path_len, 2),
                  shortest=round(shortest, 2) if shortest else None, spl=round(spl, 3))


def _write_trace(path, trace, result):
    import json
    with open(path, "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in trace + [{"result": result}]) + "\n")
    print(f"[trace] wrote {len(trace)} steps + result -> {path}")


def build_robot(c, args):
    """The robot's own software on controller `c`: (sensor, grid, recorder, follower). `args.grid`: the map it already
    has (robot/keeper.py), else it starts with an empty one."""
    sensor = ThorSensorSource(c, depth_source=make_depth_source(args.depth, args.depth_scale),
                              localizer=make_localizer(c, args.localize, args.odom_noise, args.vo))
    grid, recorder = getattr(args, "grid", None) or OccupancyGrid(), Recorder(smooth=args.smooth, substeps=args.substeps)
    return sensor, grid, recorder, Follower(c, sensor, grid, Planner(grid), recorder=recorder)


def show_live(watch, sensor, grid, recorder, follower=None) -> None:
    """Let the app see what the robot works from: picture, its depth and the map, from one instant."""
    from robot.debugview import depth_panel

    def look(rgb):
        f = sensor.read()
        grid.last_pose = f.pose
        watch.show(camera=rgb, depth=np.asarray(depth_panel(f, grid, 320)), map=grid.to_image())
        if hasattr(watch, "believes"):                # (the headset's X-ray: people only)
            watch.believes(f, grid, follower)
    recorder.show, recorder.look, recorder.keep = watch.show, look, False


def run_episode(c, args, watch=None):
    """Run one object-goal episode on controller `c` (reset to args.scene). `watch` (the app, see
    gui/session.py) gets to see it live: watch.client stands in for the OpenAI client, watch.log(text)
    gets the robot's remarks, watch.agent is set, and watch.show(**pictures) is called with the
    pictures the robot works from. Returns
    (result, recorder); result has claimed/success/steps/reason/path_len/shortest/spl, where
    `claimed` is the robot's own belief and `success` is confirmed by the simulator. Does NOT
    stop the controller, so a metrics batch can reuse it across scenes."""
    if args.brain != "ranker" and args.depth != "neural":
        raise SystemExit(f"--brain {args.brain} needs --depth neural: the map and distances GPT is shown "
                         "must come from the depth model, never from the simulator.")
    start_at = getattr(args, "start", None)
    if start_at and not hasattr(c, "place"):
        raise SystemExit("--start needs --sim mujoco.")
    here = getattr(args, "here", False)               # from where it is, everything left as it is (somebody steered it)
    if not here:
        c.reset(args.scene, **({"start": start_at} if start_at else {}))
    sensor, grid, recorder, follower = build_robot(c, args)
    if here:
        Grabber(c, sensor, follower, recorder, log=watch.log if watch else print)._stow()
    navigator = Navigator(follower, grid, recorder, sensor)
    memory = ObjectMemory()
    ag0 = c.last_event.metadata["agent"]["position"]
    start = (ag0["x"], ag0["z"])
    shortest = _shortest_len(c, args.target, start)

    dbg = {"status": "scanning", "goal": None,    # shared overlay/trace state
           "frame": None, "dets": None, "surfaces": None, "nav": None}
    if args.debug:
        from robot.debugview import compose

        def debug_frame(rgb):
            """Every panel must show the SAME instant as `rgb`. Boxes exist only for frames that
            were analysed, so any other frame gets its own depth + trust mask and no boxes."""
            f, dets, surfaces = dbg["frame"], dbg["dets"], dbg["surfaces"]
            if f is None or f.rgb is not rgb:
                f, dets, surfaces = sensor.read(), None, None
            grid.last_pose = f.pose                # robot marker: where this picture was taken
            return compose(rgb, grid, memory, args.target, status=dbg["status"], goal=dbg["goal"],
                           path=getattr(follower, "last_path", None),
                           frame=f, dets=dets, surfaces=surfaces)
        recorder.debug_compose = debug_frame
    if watch:
        show_live(watch, sensor, grid, recorder, follower)

    if args.brain in ("vision", "poi"):
        Agent, Brain = (PoiAgent, PoiBrain) if args.brain == "poi" else (VisionAgent, VisionBrain)
        log = watch.log if watch else print
        agent = Agent(c, sensor, grid, follower, memory,
                      Brain(model=args.model, client=watch.client if watch else None),
                      args.target, recorder, dbg=dbg, log=log, identify_only=args.goal != "reach")
        if watch:
            watch.agent = agent
        result = agent.run(args.max_steps)
        _judge(result, c, args.target, agent.claim)
        if args.goal == "grab" and result["claimed"]:
            if not hasattr(c, "move_arm"):
                raise SystemExit("--goal grab needs --sim mujoco: only that simulator has the arm.")
            # GPT's part is one box. The grabbing subsystem decides how; just before closing in GPT boxes it once more.
            def look_close(picture, window, chosen):
                r = agent.brain.find_close(args.target, picture, chosen)
                log(f"          close look: {r.get('seen')} -> {'yes' if r['box'] else 'NOT THERE'}")
                return r["box"]
            got = pick_up(lambda: Grabber(c, sensor, follower, recorder, dbg=dbg, log=log), agent.claim["box"],
                          look=getattr(agent, "find_again", lambda: None), look_close=look_close,
                          find_lost=lambda picture, window, chosen:
                              agent.brain.find_close(args.target, picture, chosen, knocked=True)["box"])
            result.update(reason=got["why"], claimed=got["grasped"],
                          success=c.held(accepted_types(args.target)))         # referee: really held?
            agent.trace.append({"grasp": got})
        _score(result, recorder, shortest)
        if args.trace:
            _write_trace(args.trace, agent.trace, result)
            if agent.proof is not None:               # the close-up the decision was based on
                from PIL import Image
                Image.fromarray(np.asarray(agent.proof)).save(args.trace + ".jpg")
        return result, recorder

    objects = make_object_source(args.objects, args.model)
    policy = LLMPolicy(model=args.model)

    def vlog(*a):
        if args.verbose:
            print("    .", *a)

    def perceive(step: int):
        f = sensor.read()
        dets, surfaces = objects.detect(f, args.target)       # VLM: objects + reflective surfaces
        if surfaces:
            f.surface = surface_mask(surfaces, f.depth.shape)  # rasterize BEFORE mapping
        grid.update(f)                                         # map after surfaces known (wall them)
        memory.update(dets, step, f.pose)
        dbg["frame"], dbg["dets"], dbg["surfaces"] = f, dets, surfaces   # for debug/trace
        if args.verbose:
            tv = memory.target_view(args.target)
            seen = ", ".join(sorted({d.label for d in dets})) or "-"
            surf = ", ".join(s.get("kind", "?") for s in surfaces) or "-"
            t = (f"{args.target}: cx={tv[0]:.2f} "
                 f"area={('%.3f' % tv[1]) if tv[1] is not None else '-'} dist={tv[3]:.2f} "
                 f"vis={tv[2]} conf={memory.confidence(args.target)}") if tv \
                else f"{args.target}: not in memory"
            vlog(f"perceive: saw [{seen}] surfaces=[{surf}] | {t}")
        return f

    def navigate_to_object(step: int, success_dist: float = 1.5) -> bool:
        """Image-based visual servo approach (Chaumette/Hutchinson). The VLM's monocular-DEPTH
        localization of a small object is unreliable (detections scatter across the whole map), so
        we servo on the RELIABLE image signals -- bearing (image cx) and apparent size (bbox area)
        -- and IGNORE the depth-derived world position. Bounded; on a real obstacle it falls back
        to a Nav2 recovery (back up) rather than reactively wandering. Success = target centered &
        large in the frame (or, for the oracle, visible & within success_dist)."""
        AREA_OK, CX_TOL, HFOV = 0.012, 0.30, 90.0
        misses = 0
        dbg["status"] = f"s{step} APPROACH {args.target}"
        for _ in range(20):
            tv = memory.target_view(args.target)           # (image_cx, image_area, visible, dist)
            if tv is None:
                return False
            cx, area, visible, dist = tv
            dbg["goal"] = memory.find(args.target)
            if not visible:                                # lost -> scan to re-acquire (bearing)
                misses += 1
                if misses > 8:
                    return False                           # cannot re-acquire -> drop & re-search
                recorder.step(c, "RotateRight", degrees=30)
                perceive(step)
                continue
            misses = 0
            # Closeness is METRIC distance, not image area: a large object (fridge) fills the frame
            # from across the room, so an area threshold reads "close" immediately. dist is the
            # detection's range (depth/floor-derived); triangulated position is used when trusted.
            tp = memory.trusted_position(args.target)
            if tp is not None:
                ap = c.last_event.metadata["agent"]["position"]
                dist = math.hypot(tp[0] - ap["x"], tp[1] - ap["z"])
            close = dist <= success_dist
            if abs(cx - 0.5) <= CX_TOL and close:
                vlog("approach: centered & close -> reached")
                return True
            if abs(cx - 0.5) > 0.15:                        # center on the IMAGE bearing (reliable)
                td = (cx - 0.5) * HFOV
                recorder.step(c, "RotateRight" if td > 0 else "RotateLeft", degrees=min(abs(td), 30))
            else:
                e = recorder.step(c, "MoveAhead")          # centered -> close in
                if not e.metadata["lastActionSuccess"]:
                    if close or (area is not None and area >= AREA_OK * 0.5):
                        return True                        # blocked (counter) but essentially there
                    navigator._recover(1)                  # real obstacle -> Nav2 recovery (back up)
            perceive(step)
        return False

    f = perceive(0)
    recorder.capture(c)
    for _ in range(12):                           # initial 360 scan: see what's around spawn
        recorder.step(c, "RotateRight")
        f = perceive(0)
    print(f"[agent] scan done | {memory.summary()}")

    searcher = Searcher(grid, follower.planner, navigator, memory, policy, args.target, recorder, sensor,
                        perceive, vlog, dbg=dbg)
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    trace = []
    def trace_rec(step):                          # per-step diagnostics: stdout (--verbose) + JSONL (--trace)
        if not (args.trace or args.verbose):
            return
        tv = memory.target_view(args.target)
        p = grid.prob()
        rec = {
            "step": step, "state": dbg.get("status"), "nav": dbg.get("nav"),
            "goal": [round(dbg["goal"][0], 2), round(dbg["goal"][1], 2)] if dbg.get("goal") else None,
            "coverage": round(grid.coverage(), 3), "frontiers": len(grid.frontier_clusters()),
            "map": {"occ": int((p > grid.occ_thr).sum()), "free": int((p < grid.free_thr).sum()),
                    "unknown": int(((p >= grid.free_thr) & (p <= grid.occ_thr)).sum())},
            "target": {"in_memory": memory.find(args.target) is not None,
                       "visible": bool(tv and tv[2]),
                       "cx": round(tv[0], 3) if tv else None,
                       "area": round(tv[1], 4) if (tv and tv[1] is not None) else None,
                       "dist": round(tv[3], 2) if tv else None,
                       "conf": memory.confidence(args.target),
                       "triangulated": memory.trusted_position(args.target) is not None},
            "surfaces": [s.get("kind") for s in (dbg.get("surfaces") or [])],
            "objects": [{"label": e["label"],
                         "xz": [round(e["world_xz"][0], 2), round(e["world_xz"][1], 2)],
                         "count": e["count"], "tri": e.get("triangulated", False),
                         "vis": e.get("visible", False)} for e in memory.objects],
        }
        if args.verbose:                          # rich per-step line on the console
            t, mp = rec["target"], rec["map"]
            print(f"  [diag] s{step:2d} {rec['state']} nav={rec['nav']} | cov {rec['coverage']:.0%} "
                  f"occ/free/unk {mp['occ']}/{mp['free']}/{mp['unknown']} frontiers {rec['frontiers']} "
                  f"surfaces {rec['surfaces']}")
            print(f"  [diag]   {args.target}: mem={t['in_memory']} vis={t['visible']} cx={t['cx']} "
                  f"area={t['area']} dist={t['dist']} conf={t['conf']} tri={t['triangulated']} "
                  f"| objs={len(rec['objects'])}")
        if args.trace:
            trace.append(rec)

    # Behaviour-tree-style coordinator: APPROACH (IBVS) when the target is actually visible or has
    # been seen CONSISTENTLY (not one of the scattered single-shot phantom detections); else EXPLORE.
    for step in range(args.max_steps):
        trace_rec(step)
        tv = memory.target_view(args.target)
        visible = tv is not None and tv[2]
        if visible or memory.confidence(args.target) >= 2:
            print(f"step {step:2d} | approach {args.target[:11]:11s} | "
                  f"{'in view' if visible else 'remembered'}")
            if navigate_to_object(step):
                result = {"success": True, "steps": step, "reason": "reached"}
                print(f"  -> reached {args.target}"); break
            memory.forget(args.target)            # couldn't confirm -> drop & keep exploring
            print(f"step {step:2d} | approach {args.target[:11]:11s} | unconfirmed; re-searching")
            continue

        if searcher.tick(step) == "exhausted":
            result = {"success": False, "steps": step, "reason": "exhausted"}
            print(f"  -> search exhausted (coverage {grid.coverage():.0%}); {args.target} not found")
            break

    result["claimed"] = result["success"]
    _judge(result, c, args.target)
    _score(result, recorder, shortest)
    if args.trace:
        _write_trace(args.trace, trace, result)
    return result, recorder


def main() -> None:
    ap = common_parser("Stage 4: LLM object-goal navigation on the honest autonomy stack.")
    ap.add_argument("--model", default=None, help="override OPENAI_MODEL")
    ap.add_argument("--start", default=None, metavar="X,Z,YAW", type=lambda s: tuple(map(float, s.split(","))),
                    help="where the robot starts (m, m, degrees clockwise; MuJoCo only)")
    add_brain_arg(ap)
    add_goal_arg(ap)
    add_depth_arg(ap)
    add_objects_arg(ap)
    add_localize_arg(ap)
    args = ap.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY first.")
    c = build_controller(args.scene, args.width, args.height, depth=args.depth == "thor",
                         sim=args.sim)
    result, recorder = run_episode(c, args)
    print(f"[agent] RESULT: {result}")
    c.stop()
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)


if __name__ == "__main__":
    main()
