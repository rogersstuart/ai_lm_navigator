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
    for _ in range(12):                           # initial 360 scan: see what's around spawn
        recorder.step(c, "RotateRight")
        f = perceive(0)

    feedback = ""
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    for step in range(args.max_steps):
        if memory.visible_target(args.target):
            result = {"success": True, "steps": step, "reason": "reached"}
            print(f"  -> {args.target} in view & within reach"); break

        cur = (f.pose.x, f.pose.z)
        known = memory.find(args.target)
        if known is not None:
            # The target has been recognized -> drive straight to it (the LLM's job is done).
            print(f"step {step:2d} | approach {args.target[:13]:13s} | recognized; driving to it")
            goal, chosen = known, args.target
        else:
            frontier = grid.nearest_frontier(cur)
            map_note = "unexplored frontier remains" if frontier else "area largely explored"
            d = policy.decide(args.target, memory.summary(), map_note, feedback)
            feedback = ""
            print(f"step {step:2d} | {d['action']:7s} {d['target'][:13]:13s} | {d['reasoning'][:52]}")
            if d["action"] == "done":
                feedback = "You said done but the TARGET is not in view & within reach. Keep going."
                continue
            chosen = d["target"] if d["action"] == "goto" else "frontier"
            goal = (memory.find(d["target"]) if d["action"] == "goto" else None) or frontier

        if goal is None:                          # nothing known and nothing to explore -> scan
            for _ in range(6):
                recorder.step(c, "RotateRight")
                f = perceive(step)
            continue

        res = follower.goto(goal, max_actions=max(8, args.max_steps - step), log=False)
        f = perceive(step)
        if known is None and res["status"] == "arrived" and res["actions"] == 0:
            # Already standing at that landmark and the target isn't here -> don't revisit it.
            feedback = (f"You are already at the {chosen} and the {args.target} is not here. "
                        "Explore a new area instead of going back to it.")
            fr = grid.nearest_frontier((f.pose.x, f.pose.z))
            if fr is not None:
                follower.goto(fr, max_actions=20, log=False)
                f = perceive(step)

    print(f"[agent] RESULT: {result}")
    c.stop()
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)


if __name__ == "__main__":
    main()
