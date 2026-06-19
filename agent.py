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

from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.planner import Planner
from robot.policy import LLMPolicy
from robot.runner import (Recorder, add_depth_arg, add_localize_arg, add_objects_arg,
                          build_controller, common_parser, make_depth_source, make_localizer,
                          make_object_source, save_video)
from robot.sensors import ThorSensorSource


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
    sensor = ThorSensorSource(c, depth_source=make_depth_source(args.depth, args.depth_scale),
                              localizer=make_localizer(c, args.localize, args.odom_noise, args.vo))
    grid = OccupancyGrid()
    planner = Planner(grid)
    recorder = Recorder(smooth=args.smooth, substeps=args.substeps)
    follower = Follower(c, sensor, grid, planner, recorder=recorder)
    objects = make_object_source(args.objects)
    memory = ObjectMemory()
    policy = LLMPolicy(model=args.model)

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

    def approach_target(step: int, budget: int = 40) -> bool:
        """IBVS final approach: servo on the target's IMAGE position (depth-INDEPENDENT) -- keep it
        centered horizontally and drive forward until it fills enough of the frame, looking down to
        catch objects on surfaces. No chasing a jittery depth-derived point. Traced (--verbose)."""
        AREA_OK, CX_TOL, HFOV = 0.012, 0.14, 90.0
        misses, looked_down, acted, outcome = 0, False, 0, "budget"
        for _ in range(budget):
            perceive(step)
            v = memory.target_view(args.target)          # (image_cx, image_area, visible_now, dist)
            if v is None or not v[2]:                     # not detected in this frame
                if not looked_down:                       # objects sit on surfaces -> look down once
                    recorder.step(c, "LookDown"); looked_down = True
                    vlog("approach: target not in view -> look down")
                elif misses >= 14:
                    outcome = "lost"; break               # can't re-acquire -> give up this approach
                else:
                    recorder.step(c, "RotateRight", degrees=20)
                    vlog(f"approach: target not in view (miss {misses}) -> search-rotate")
                misses += 1; acted += 1
                continue
            misses = 0
            cx, area, _, dist = v
            close = area >= AREA_OK if area is not None else dist <= 1.5
            tol = 0.30 if close else CX_TOL               # stop chasing centering once it fills frame
            astr = (f"cx={cx:.2f} area={('%.3f' % area) if area is not None else '-'} "
                    f"dist={dist:.2f} close={close}")
            if abs(cx - 0.5) <= tol and close:
                outcome = "reached"; vlog(f"approach: {astr} -> REACHED"); break
            if abs(cx - 0.5) > tol:                       # center it: turn by the image offset
                td = (cx - 0.5) * HFOV
                recorder.step(c, "RotateRight" if td > 0 else "RotateLeft", degrees=min(abs(td), 20))
                vlog(f"approach: {astr} -> center {td:+.0f}deg")
            else:
                e = recorder.step(c, "MoveAhead")         # centered but not close -> drive in
                if not e.metadata["lastActionSuccess"]:
                    if (area is not None and area >= AREA_OK * 0.5) or (area is None and dist <= 1.7):
                        outcome = "reached"; vlog(f"approach: {astr} -> blocked+near REACHED"); break
                    recorder.step(c, "RotateRight", degrees=25)
                    vlog(f"approach: {astr} -> blocked, sidestep")
                else:
                    vlog(f"approach: {astr} -> advance")
            acted += 1
        if looked_down:
            recorder.step(c, "LookUp")
        print(f"[agent] approach {args.target}: {outcome} after {acted} actions")
        return outcome == "reached"

    f = perceive(0)
    recorder.capture(c)
    for _ in range(12):                           # initial 360 scan: see what's around spawn
        recorder.step(c, "RotateRight")
        f = perceive(0)
    print(f"[agent] scan done | {memory.summary()}")

    feedback = ""
    searched: list = []        # world positions already checked (episodic "I looked here")
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    for step in range(args.max_steps):
        if memory.visible_target(args.target):
            result = {"success": True, "steps": step, "reason": "reached"}
            print(f"  -> reached {args.target} (in view & within reach)"); break

        cur = (f.pose.x, f.pose.z)
        # Only commit to an approach once the target has been corroborated (>=2 detections),
        # so a single jittery VLM detection can't send us chasing a phantom.
        known = memory.find(args.target) if memory.confidence(args.target) >= 2 else None
        if known is not None:
            # Target recognized -> get near via the planner if far, then reactively close in.
            print(f"step {step:2d} | approach {args.target[:13]:13s} | recognized; closing in")
            if math.dist(cur, known) > 2.0:
                follower.goto(known, max_actions=max(8, args.max_steps - step), log=False)
                f = perceive(step)
            if approach_target(step):
                result = {"success": True, "steps": step, "reason": "reached"}
                print(f"  -> reached {args.target}"); break
            # Couldn't confirm (bad/occluded detection) -> forget it and search from elsewhere.
            memory.forget(args.target)
            feedback = (f"You went to where the {args.target} seemed to be but couldn't confirm "
                        "it; keep searching from a new vantage.")
            continue

        frontier = grid.nearest_frontier(cur)
        note = "unexplored frontier remains." if frontier else "area largely explored."
        if searched:
            note += f" You have already searched {len(searched)} spot(s) without finding it."
        d = policy.decide(args.target, memory.summary(), note, feedback)
        feedback = ""
        print(f"step {step:2d} | {d['action']:7s} {d['target'][:13]:13s} | {d['reasoning'][:52]}")
        if d["action"] == "done":
            feedback = "You said done but the TARGET is not in view & within reach. Keep going."
            continue

        chosen = d["target"] if d["action"] == "goto" else "frontier"
        landmark = memory.find(d["target"]) if d["action"] == "goto" else None
        if landmark is not None and any(math.dist(landmark, s) < 1.5 for s in searched):
            landmark = None       # already checked there -> force exploration instead
            feedback = (f"You already searched near the {chosen} and the {args.target} was not "
                        "there. Go somewhere you have NOT searched.")
        goal = landmark or frontier

        if goal is None:                          # nothing new known and nothing to explore -> scan
            for _ in range(6):
                recorder.step(c, "RotateRight")
                f = perceive(step)
            continue

        follower.goto(goal, max_actions=max(8, args.max_steps - step), log=False)
        f = perceive(step)
        if landmark is not None:                  # we went to a landmark; remember we checked it
            searched.append(landmark)

    print(f"[agent] RESULT: {result}")
    c.stop()
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)


if __name__ == "__main__":
    main()
