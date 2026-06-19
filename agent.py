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

    def _bearing_err(goal, pose):
        return (math.degrees(math.atan2(goal[0] - pose.x, goal[1] - pose.z))
                - pose.yaw_deg + 180) % 360 - 180

    def approach_target(step: int, budget: int = 30, reach: float = 1.5) -> bool:
        """Two phases: (1) close the distance to the target's tracked location (proximity, minimal
        turning -- no continuous visibility needed), then (2) turn to FACE it and confirm it is
        actually in view. Success requires SEEING the target up close, but the facing is a clean
        one-direction scan so it never twitches left-right."""
        # Phase 1 -- get within reach of the remembered position.
        for _ in range(budget):
            if memory.visible_target(args.target):
                return True
            goal = memory.find(args.target)
            if goal is None:
                return False
            p = sensor.read().pose
            dist = math.hypot(goal[0] - p.x, goal[1] - p.z)
            if dist <= reach:
                break
            err = _bearing_err(goal, p)
            if abs(err) > 25:                           # only steer when well off course
                recorder.step(c, "RotateRight" if err > 0 else "RotateLeft", degrees=min(abs(err), 45))
            else:
                e = recorder.step(c, "MoveAhead")
                if not e.metadata["lastActionSuccess"]:
                    if dist <= reach + 0.8:
                        break                           # blocked (counter) but essentially there
                    recorder.step(c, "RotateRight", degrees=45)
            perceive(step)

        # Phase 2 -- look DOWN (objects sit on surfaces below the camera), face the target, then
        # scan one direction until it is actually in view; restore the camera before returning.
        recorder.step(c, "LookDown")
        perceive(step)
        goal = memory.find(args.target)
        if goal is not None:
            err = _bearing_err(goal, sensor.read().pose)
            if abs(err) > 12:
                recorder.step(c, "RotateRight" if err > 0 else "RotateLeft", degrees=min(abs(err), 45))
                perceive(step)
        found = False
        for _ in range(12):
            if memory.visible_target(args.target):
                found = True
                break
            recorder.step(c, "RotateRight", degrees=30)  # smooth one-direction look-around
            perceive(step)
        recorder.step(c, "LookUp")                       # restore level camera
        perceive(step)
        return found or memory.visible_target(args.target)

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
