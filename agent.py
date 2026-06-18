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
                              localizer=make_localizer(c, args.localize, args.odom_noise))
    grid = OccupancyGrid()
    planner = Planner(grid)
    recorder = Recorder(smooth=args.smooth, substeps=args.substeps)
    follower = Follower(c, sensor, grid, planner, recorder=recorder)
    objects = make_object_source(args.objects)
    memory = ObjectMemory()
    policy = LLMPolicy(model=args.model)

    def perceive(step: int):
        f = sensor.read()
        grid.update(f)
        memory.update(objects.detect(f), step)
        return f

    f = perceive(0)
    recorder.capture(c)
    feedback = ""
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    for step in range(args.max_steps):
        if memory.visible_target(args.target):
            result = {"success": True, "steps": step, "reason": "reached"}
            print(f"  -> {args.target} in view & within reach"); break

        cur = (f.pose.x, f.pose.z)
        frontier = grid.nearest_frontier(cur)
        map_note = "unexplored frontier remains" if frontier else "area largely explored"
        d = policy.decide(args.target, memory.summary(), map_note, feedback)
        feedback = ""
        print(f"step {step:2d} | {d['action']:7s} {d['target'][:14]:14s} | {d['reasoning'][:54]}")

        if d["action"] == "done":
            if memory.visible_target(args.target):
                result = {"success": True, "steps": step, "reason": "declared_done"}; break
            feedback = "You said done but the TARGET is not in view and within reach. Keep going."
            continue

        if d["action"] == "goto":
            goal = memory.find(d["target"]) or memory.find(args.target)
            if goal is None:                      # asked to go to something unknown -> explore
                goal = frontier
        else:                                     # explore
            goal = frontier

        if goal is None:                          # nothing to explore: rotate to scan
            recorder.step(c, "RotateRight"); f = perceive(step); continue

        follower.goto(goal, max_actions=max(8, args.max_steps - step), log=False)
        f = perceive(step)

    print(f"[agent] RESULT: {result}")
    c.stop()
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)


if __name__ == "__main__":
    main()
