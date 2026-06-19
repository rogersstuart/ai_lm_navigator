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

    def approach_target(known, step: int, budget: int = 25) -> bool:
        """Local reactive servo to a recognized target: face it, move in, perceiving each step --
        so a mug on a counter (which the global planner won't path onto) still gets within reach
        and view. Returns True once the target is confirmed in view and close."""
        f2 = sensor.read()
        for _ in range(budget):
            if memory.visible_target(args.target):
                return True
            dx, dz = known[0] - f2.pose.x, known[1] - f2.pose.z
            dist = math.hypot(dx, dz)
            err = (math.degrees(math.atan2(dx, dz)) - f2.pose.yaw_deg + 180) % 360 - 180
            if abs(err) > 20:
                recorder.step(c, "RotateRight" if err > 0 else "RotateLeft")
            elif dist > 1.0:
                e = recorder.step(c, "MoveAhead")
                if not e.metadata["lastActionSuccess"]:
                    recorder.step(c, "RotateRight")     # blocked (the counter) -> turn and retry
            else:
                recorder.step(c, "RotateLeft")          # close: pan to bring it into frame
            f2 = perceive(step)
        return memory.visible_target(args.target)

    f = perceive(0)
    recorder.capture(c)
    for _ in range(12):                           # initial 360 scan: see what's around spawn
        recorder.step(c, "RotateRight")
        f = perceive(0)

    feedback = ""
    searched: list = []        # world positions already checked (episodic "I looked here")
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    for step in range(args.max_steps):
        if memory.visible_target(args.target):
            result = {"success": True, "steps": step, "reason": "reached"}
            print(f"  -> {args.target} in view & within reach"); break

        cur = (f.pose.x, f.pose.z)
        known = memory.find(args.target)
        if known is not None:
            # Target recognized -> get near via the planner if far, then reactively close in.
            print(f"step {step:2d} | approach {args.target[:13]:13s} | recognized; closing in")
            if math.dist(cur, known) > 2.0:
                follower.goto(known, max_actions=max(8, args.max_steps - step), log=False)
                f = perceive(step)
            if approach_target(known, step):
                result = {"success": True, "steps": step, "reason": "reached"}
                print(f"  -> {args.target} in view & within reach"); break
            # Couldn't confirm (bad/occluded detection) -> forget it and search from elsewhere.
            for k in [k for k in memory.objects
                      if args.target.lower() in k or k in args.target.lower()]:
                memory.objects.pop(k, None)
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
