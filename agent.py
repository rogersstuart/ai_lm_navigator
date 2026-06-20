"""Stage 4: the full object-goal navigation agent.

The honest stack end-to-end: camera -> depth (neural) -> occupancy map; camera -> object
perception (vision-LLM) -> object memory; EKF odometry for pose; and the LLM POLICY reasoning
over memory + map to issue high-level goto/explore, which the planner + follower actually drive.
This is the payoff: the LLM reasons its way to a target ("a mug lives by the coffee machine ->
goto there"), instead of v0's spin-in-place flailing.

    # fully honest config (RGB-only perception + odometry):
    python agent.py --scene FloorPlan10 --target Mug --depth neural --objects vlm \
        --localize --smooth --fps 24 --video run.mp4
    # fast oracle config to test the reasoning loop:
    python agent.py --scene FloorPlan10 --target Mug

Setup: run_colab.ipynb cells 1-2; OPENAI_API_KEY set.
"""

from __future__ import annotations

import math
import os

import numpy as np

from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.navigator import Navigator
from robot.planner import Planner
from robot.policy import LLMPolicy
from robot.searcher import Searcher
from robot.runner import (Recorder, add_depth_arg, add_localize_arg, add_objects_arg,
                          build_controller, common_parser, make_depth_source, make_localizer,
                          make_object_source, save_video)
from robot.sensors import ThorSensorSource


def _shortest_len(c, target, start):
    """Geodesic shortest-path length from `start` to the nearest `target` object (best-effort;
    falls back to straight-line if THOR's path query is unavailable)."""
    objs = [o for o in c.last_event.metadata["objects"] if o["objectType"] == target]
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


def run_episode(c, args):
    """Run one object-goal episode on controller `c` (reset to args.scene). Returns
    (result, recorder); result has success/steps/reason/path_len/shortest/spl. Does NOT stop
    the controller, so a metrics batch can reuse it across scenes."""
    c.reset(args.scene)
    sensor = ThorSensorSource(c, depth_source=make_depth_source(args.depth, args.depth_scale),
                              localizer=make_localizer(c, args.localize, args.odom_noise, args.vo))
    grid = OccupancyGrid()
    planner = Planner(grid)
    recorder = Recorder(smooth=args.smooth, substeps=args.substeps)
    follower = Follower(c, sensor, grid, planner, recorder=recorder)
    navigator = Navigator(follower, grid, recorder, sensor)
    objects = make_object_source(args.objects)
    memory = ObjectMemory()
    policy = LLMPolicy(model=args.model)
    ag0 = c.last_event.metadata["agent"]["position"]
    start = (ag0["x"], ag0["z"])
    shortest = _shortest_len(c, args.target, start)

    def vlog(*a):
        if args.verbose:
            print("    .", *a)

    def perceive(step: int):
        f = sensor.read()
        grid.update(f)
        dets = objects.detect(f, args.target)                 # target-aware recognition
        memory.update(dets, step)
        if args.verbose:
            tv = memory.target_view(args.target)
            seen = ", ".join(sorted({d.label for d in dets})) or "-"
            t = (f"{args.target}: cx={tv[0]:.2f} "
                 f"area={('%.3f' % tv[1]) if tv[1] is not None else '-'} dist={tv[3]:.2f} "
                 f"vis={tv[2]} conf={memory.confidence(args.target)}") if tv \
                else f"{args.target}: not in memory"
            vlog(f"perceive: saw [{seen}] | {t}")
        return f

    def navigate_to_object(step: int, success_dist: float = 1.5) -> bool:
        """Standard navigate-then-servo object reach (mobile-manipulation pattern). The global
        PLANNER handles the long-range drive to the vicinity (no wandering); a BOUNDED visual servo
        then homes in on the LIVE detection for the final approach -- robust to the noisy monocular
        localization that makes a pure planner-to-standoff land in the wrong place. Success =
        target visible AND within success_dist of its (refined) detected position."""
        g = memory.find(args.target)
        if g is None:
            return False
        p = sensor.read().pose
        if math.hypot(g[0] - p.x, g[1] - p.z) > 3.0:       # FAR: NavigateToPose to a LOS standoff
            blocked, _ = planner._layers()
            standoff = searcher._viewpoint(g, (p.x, p.z), blocked)
            dbg["status"] = f"s{step} NAVIGATE {args.target}"
            dbg["goal"] = standoff
            navigator.navigate_to_pose(standoff, max_actions=max(12, args.max_steps - step))
            perceive(step)
        # NEAR: bounded visual servo -- scan to acquire, then face + drive to the live detection.
        dbg["status"] = f"s{step} APPROACH {args.target}"
        for _ in range(18):
            tv = memory.target_view(args.target)
            g = memory.find(args.target)
            p = sensor.read().pose
            if g is None:
                return False
            dbg["goal"] = g
            dist = math.hypot(g[0] - p.x, g[1] - p.z)
            if tv is not None and tv[2] and dist <= success_dist:
                vlog("approach: visible & within reach -> reached")
                return True
            if tv is not None and tv[2]:                   # visible -> home in on it
                err = (math.degrees(math.atan2(g[0] - p.x, g[1] - p.z)) - p.yaw_deg + 180) % 360 - 180
                if abs(err) > 20:
                    recorder.step(c, "RotateRight" if err > 0 else "RotateLeft", degrees=min(abs(err), 45))
                else:
                    e = recorder.step(c, "MoveAhead")
                    if not e.metadata["lastActionSuccess"] and dist <= success_dist + 0.6:
                        return True                        # blocked (counter) but within reach
            else:                                          # lost -> scan to re-acquire
                recorder.step(c, "RotateRight", degrees=30)
            perceive(step)
        return False

    dbg = {"status": "scanning", "goal": None}    # shared overlay state for the debug video
    if args.debug:
        from robot.debugview import compose
        recorder.debug_compose = lambda rgb: compose(
            rgb, grid, memory, args.target, status=dbg["status"], goal=dbg["goal"],
            path=getattr(follower, "last_path", None))

    f = perceive(0)
    recorder.capture(c)
    for _ in range(12):                           # initial 360 scan: see what's around spawn
        recorder.step(c, "RotateRight")
        f = perceive(0)
    print(f"[agent] scan done | {memory.summary()}")

    searcher = Searcher(grid, planner, navigator, memory, policy, args.target, recorder, sensor,
                        perceive, vlog, dbg=dbg)
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    # Behaviour-tree-style coordinator: target on the semantic map -> NAVIGATE_TO_OBJECT; else
    # EXPLORE (semantic frontier). Motion is planner-driven throughout (no reactive servo).
    for step in range(args.max_steps):
        if memory.find(args.target) is not None:
            print(f"step {step:2d} | navigate {args.target[:11]:11s} | to mapped target")
            if navigate_to_object(step):
                result = {"success": True, "steps": step, "reason": "reached"}
                print(f"  -> reached {args.target}"); break
            memory.forget(args.target)            # couldn't confirm -> drop & keep exploring
            print(f"step {step:2d} | navigate {args.target[:11]:11s} | unconfirmed; re-searching")
            continue

        if searcher.tick(step) == "exhausted":
            result = {"success": False, "steps": step, "reason": "exhausted"}
            print(f"  -> search exhausted (coverage {grid.coverage():.0%}); {args.target} not found")
            break

    path_len = recorder.path_len
    if result["success"] and shortest:
        spl = shortest / max(shortest, path_len) if path_len > 0 else 1.0
    else:
        spl = 0.0
    result.update(path_len=round(path_len, 2),
                  shortest=round(shortest, 2) if shortest else None, spl=round(spl, 3))
    return result, recorder


def main() -> None:
    ap = common_parser("Stage 4: LLM object-goal navigation on the honest autonomy stack.")
    ap.add_argument("--model", default=None, help="override OPENAI_MODEL")
    add_depth_arg(ap)
    add_objects_arg(ap)
    add_localize_arg(ap)
    args = ap.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY first.")
    c = build_controller(args.scene, args.width, args.height, depth=True)
    result, recorder = run_episode(c, args)
    print(f"[agent] RESULT: {result}")
    c.stop()
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)


if __name__ == "__main__":
    main()
