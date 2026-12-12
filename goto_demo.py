"""Stage 1b verification: does the lower-level driver actually NAVIGATE?

Seeds the occupancy map with a spin, then asks the Follower to `goto` the target object's
location, building the map and replanning as it goes. Saves the final occupancy map (always)
and, with --video, the traversal -- so we can see a real path being driven (the behaviour
v0's spin-in-place agent lacked). The goal coordinate comes from THOR metadata: this stage
tests the DRIVER; the LLM choosing/seeing goals comes in Stage 4.

    python goto_demo.py --scene FloorPlan10 --target Fridge --out goto_demo --video run.mp4

Note: pick a FAR target -- a Mug spawns ~0.8 m away (inside the arrival radius), so it would
"arrive" immediately and prove nothing. Setup: run_colab.ipynb cells 1-2.
"""

from __future__ import annotations

import os

import imageio.v2 as imageio

from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.planner import Planner
from robot.runner import (Recorder, add_depth_arg, add_localize_arg, build_controller,
                          common_parser, make_depth_source, make_localizer, save_video)
from robot.sensors import ThorSensorSource


def main() -> None:
    ap = common_parser("Stage 1b: A* + goto follower -- drive to a target object's location.")
    ap.add_argument("--out", default="goto_demo", help="dir for the saved occupancy map")
    add_depth_arg(ap)
    add_localize_arg(ap)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    c = build_controller(args.scene, args.width, args.height, depth=args.depth == "thor",
                         sim=args.sim)
    sensor = ThorSensorSource(c, depth_source=make_depth_source(args.depth, args.depth_scale),
                              localizer=make_localizer(c, args.localize, args.odom_noise, args.vo))
    grid = OccupancyGrid()
    planner = Planner(grid)
    recorder = Recorder(smooth=args.smooth, substeps=args.substeps)
    follower = Follower(c, sensor, grid, planner, recorder=recorder)

    targets = [o for o in c.last_event.metadata["objects"] if o["objectType"] == args.target]
    if not targets:
        raise SystemExit(f"No {args.target} in {args.scene}.")
    tgt = min(targets, key=lambda o: o["distance"])
    goal = (tgt["position"]["x"], tgt["position"]["z"])
    start = (c.last_event.metadata["agent"]["position"]["x"],
             c.last_event.metadata["agent"]["position"]["z"])
    line = ((goal[0] - start[0]) ** 2 + (goal[1] - start[1]) ** 2) ** 0.5
    print(f"[goto_demo] start={start} goal({args.target})={goal} straight-line={line:.2f} m")

    recorder.capture(c)
    grid.update(sensor.read())
    for _ in range(12):                      # seed the map: one full turn
        recorder.step(c, "RotateRight")
        grid.update(sensor.read())

    result = follower.goto(goal, max_actions=args.max_steps)
    print(f"[goto_demo] RESULT: {result}")

    imageio.imwrite(f"{args.out}/occupancy_map.png", grid.to_image())
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)
    c.stop()


if __name__ == "__main__":
    main()
