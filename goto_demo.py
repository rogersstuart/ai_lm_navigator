"""Stage 1b verification: does the lower-level driver actually NAVIGATE?

Seeds the occupancy map with a spin, then asks the Follower to `goto` the target object's
location, building the map and replanning as it goes. Saves a video of the traversal and the
final occupancy map so we can see a real path being driven (the behaviour v0's spin-in-place
agent lacked). The goal coordinate is taken from THOR metadata -- this stage tests the
DRIVER; the LLM choosing/seeing goals comes in Stage 4.

    python goto_demo.py --scene FloorPlan10 --target Mug

Setup: see run_colab.ipynb cells 1-2 (libnvidia-gl + Vulkan ICD).
"""

from __future__ import annotations

import argparse

import imageio.v2 as imageio
import numpy as np

from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.planner import Planner
from robot.sensors import ThorSensorSource


def build_controller(scene, width, height):
    from ai2thor.controller import Controller
    try:
        from ai2thor.platform import CloudRendering
        platform = CloudRendering
    except Exception:
        platform = None
    kw = dict(agentMode="default", scene=scene, gridSize=0.25, rotateStepDegrees=30,
              snapToGrid=False, fieldOfView=90, width=width, height=height,
              renderDepthImage=True, renderInstanceSegmentation=False)
    if platform is not None:
        kw["platform"] = platform
    return Controller(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="FloorPlan10")
    ap.add_argument("--target", default="Mug")
    ap.add_argument("--out", default="goto_demo")
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--max-actions", type=int, default=80)
    args = ap.parse_args()

    import os
    os.makedirs(args.out, exist_ok=True)
    c = build_controller(args.scene, args.width, args.height)
    sensor = ThorSensorSource(c)
    grid = OccupancyGrid()
    planner = Planner(grid)
    follower = Follower(c, sensor, grid, planner)

    targets = [o for o in c.last_event.metadata["objects"] if o["objectType"] == args.target]
    if not targets:
        raise SystemExit(f"No {args.target} in {args.scene}.")
    tgt = min(targets, key=lambda o: o["distance"])
    goal = (tgt["position"]["x"], tgt["position"]["z"])
    start = (c.last_event.metadata["agent"]["position"]["x"],
             c.last_event.metadata["agent"]["position"]["z"])
    print(f"[goto_demo] start={start} goal({args.target})={goal} "
          f"straight-line={((goal[0]-start[0])**2 + (goal[1]-start[1])**2) ** 0.5:.2f} m")

    frames = []
    grid.update(sensor.read())
    for _ in range(12):                      # seed the map: one full turn
        c.step(action="RotateRight")
        grid.update(sensor.read())
        frames.append(c.last_event.frame)

    result = follower.goto(goal, max_actions=args.max_actions, frames=frames)
    print(f"[goto_demo] RESULT: {result}")

    imageio.imwrite(f"{args.out}/occupancy_map.png", grid.to_image())
    if frames:
        imageio.mimwrite(f"{args.out}/traversal.mp4", frames, fps=4, macro_block_size=1)
        print(f"[goto_demo] wrote {len(frames)} frames -> {args.out}/traversal.mp4")
    c.stop()


if __name__ == "__main__":
    main()
