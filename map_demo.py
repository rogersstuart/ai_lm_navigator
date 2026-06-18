"""Stage 1 verification: drive a scripted trajectory in AI2-THOR, build the occupancy grid
from ground-truth depth, and save images so we can VISUALLY confirm the depth back-projection
and coordinate frames are correct before A*/goto is built on top.

Run on a GPU runtime (see run_colab.ipynb cells 1-2 for setup):
    python map_demo.py --scene FloorPlan10 --out map_demo

Sanity expectations in the saved occupancy_map.png:
  - a roughly star/fan of WHITE free-space around the agent (red dot), growing as it spins,
  - BLACK walls at the room boundary at plausible distances,
  - the green heading tick pointing into space the agent actually faced.
If walls land behind the agent or the map looks mirrored/rotated, the camera->world basis in
mapping.py needs a sign fix -- that's exactly what this demo is for.
"""

from __future__ import annotations

import argparse
import os

import imageio.v2 as imageio
import numpy as np

from robot.mapping import OccupancyGrid
from robot.sensors import ThorSensorSource


def build_controller(scene: str, width: int, height: int):
    from ai2thor.controller import Controller
    try:
        from ai2thor.platform import CloudRendering
        platform = CloudRendering
    except Exception:
        platform = None
    kwargs = dict(agentMode="default", scene=scene, gridSize=0.25, rotateStepDegrees=30,
                  snapToGrid=False, fieldOfView=90, width=width, height=height,
                  renderDepthImage=True, renderInstanceSegmentation=False)
    if platform is not None:
        kwargs["platform"] = platform
    return Controller(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="FloorPlan10")
    ap.add_argument("--out", default="map_demo")
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--height", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    c = build_controller(args.scene, args.width, args.height)
    sensor = ThorSensorSource(c)
    grid = OccupancyGrid()

    # Scripted trajectory: spin a full turn (map all around), then probe forward, then spin
    # again. Pure metadata-free -- this stage tests perception/mapping, not the LLM.
    plan = ["Pass"] + ["RotateRight"] * 12 + ["MoveAhead"] * 3 + ["RotateRight"] * 12
    frames_rgb = []
    for i, action in enumerate(plan):
        c.step(action=action)
        f = sensor.read()
        grid.update(f)
        frames_rgb.append(f.rgb)
        if i % 6 == 0:
            d = f.depth
            print(f"step {i:2d} {action:11s} | depth m: min={np.nanmin(d):.2f} "
                  f"max={np.nanmax(d):.2f} | occupied cells={(grid.prob() > 0.65).sum()}")

    imageio.imwrite(f"{args.out}/occupancy_map.png", grid.to_image())
    imageio.imwrite(f"{args.out}/last_rgb.png", frames_rgb[-1])
    imageio.imwrite(f"{args.out}/last_depth.png",
                    (np.clip(sensor.read().depth / grid.max_range, 0, 1) * 255).astype(np.uint8))
    p = grid.prob()
    print(f"[map_demo] saved -> {args.out}/  | free={ (p<0.35).sum() } "
          f"occupied={ (p>0.65).sum() } unknown={ ((p>=0.35)&(p<=0.65)).sum() }")
    c.stop()


if __name__ == "__main__":
    main()
