"""Stage 1 verification: drive a scripted trajectory in AI2-THOR, build the occupancy grid
from ground-truth depth, and save images so we can VISUALLY confirm the depth back-projection
and coordinate frames are correct before A*/goto is built on top.

    python map_demo.py --scene FloorPlan10 --out map_demo [--video spin.mp4]

Setup: see run_colab.ipynb cells 1-2 (libnvidia-gl + Vulkan ICD).

Sanity expectations in occupancy_map.png:
  - a WHITE free-space fan around the agent (red dot), growing as it spins,
  - BLACK walls at the room boundary at plausible distances,
  - the green heading tick pointing into space the agent actually faced.
Mirrored/rotated => a sign flip in robot/mapping.py's camera->world basis.
"""

from __future__ import annotations

import os

import imageio.v2 as imageio
import numpy as np

from robot.mapping import OccupancyGrid
from robot.runner import (Recorder, add_depth_arg, add_localize_arg, build_controller,
                          common_parser, make_depth_source, make_localizer, save_video)
from robot.sensors import ThorSensorSource


def main() -> None:
    ap = common_parser("Stage 1: build + visualise the occupancy grid from depth.")
    ap.add_argument("--out", default="map_demo", help="dir for the saved map/rgb/depth images")
    add_depth_arg(ap)
    add_localize_arg(ap)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    c = build_controller(args.scene, args.width, args.height, depth=args.depth == "thor",
                         sim=args.sim)
    sensor = ThorSensorSource(c, depth_source=make_depth_source(args.depth, args.depth_scale),
                              localizer=make_localizer(c, args.localize, args.odom_noise, args.vo))
    grid = OccupancyGrid()
    recorder = Recorder(smooth=args.smooth, substeps=args.substeps)

    # Scripted trajectory (no LLM -- this tests perception/mapping in isolation):
    # spin a full turn, probe forward, spin again.
    plan = ["RotateRight"] * 12 + ["MoveAhead"] * 3 + ["RotateRight"] * 12
    recorder.capture(c)
    grid.update(sensor.read())
    for i, action in enumerate(plan):
        recorder.step(c, action)
        f = sensor.read()
        grid.update(f)
        if i % 6 == 0:
            print(f"step {i:2d} {action:11s} | depth m: min={np.nanmin(f.depth):.2f} "
                  f"max={np.nanmax(f.depth):.2f} | occupied={(grid.prob() > 0.65).sum()}")

    imageio.imwrite(f"{args.out}/occupancy_map.png", grid.to_image())
    imageio.imwrite(f"{args.out}/last_rgb.png", recorder.frames[-1])
    last = sensor.read().depth
    imageio.imwrite(f"{args.out}/last_depth.png",
                    (np.clip(last / grid.max_range, 0, 1) * 255).astype(np.uint8))
    p = grid.prob()
    print(f"[map_demo] saved -> {args.out}/ | free={(p < 0.35).sum()} "
          f"occupied={(p > 0.65).sum()} unknown={((p >= 0.35) & (p <= 0.65)).sum()}")
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)
    c.stop()


if __name__ == "__main__":
    main()
