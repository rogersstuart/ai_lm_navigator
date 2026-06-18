"""Shared entry-point plumbing so navigator.py / map_demo.py / goto_demo.py behave the same:
one AI2-THOR controller builder, one video writer, and one common set of CLI switches.
"""

from __future__ import annotations

import argparse


def build_controller(scene: str, width: int, height: int, depth: bool = False, fov: int = 90):
    """Build an AI2-THOR Controller, preferring headless CloudRendering (Colab/GPU box).
    `depth=True` enables event.depth_frame (needed by the mapping stack)."""
    from ai2thor.controller import Controller
    try:
        from ai2thor.platform import CloudRendering
        platform = CloudRendering
    except Exception:
        platform = None                    # fall back to default local display/GPU
    kwargs = dict(agentMode="default", scene=scene, gridSize=0.25, rotateStepDegrees=30,
                  snapToGrid=False, fieldOfView=fov, width=width, height=height,
                  renderDepthImage=depth, renderInstanceSegmentation=False)
    if platform is not None:
        kwargs["platform"] = platform
    return Controller(**kwargs)


def save_video(frames, path: str, fps: int = 4) -> None:
    """Write RGB frames to a video (.mp4 needs imageio-ffmpeg; .gif needs nothing)."""
    import imageio.v2 as imageio
    # macro_block_size=1 avoids forced resizing when dims aren't divisible by 16 (e.g. 300).
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)
    print(f"[video] wrote {len(frames)} frames @ {fps}fps -> {path}")


def common_parser(description: str) -> argparse.ArgumentParser:
    """Switches shared by every entry point. Scripts add their own extras on top."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--scene", default="FloorPlan10", help="iTHOR scene (kitchens: FloorPlan1-30)")
    ap.add_argument("--target", default="Mug", help="target objectType")
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=60, help="max primitive steps")
    ap.add_argument("--video", default=None, help="write the run's frames here (.mp4 or .gif)")
    ap.add_argument("--fps", type=int, default=4, help="frames per second for --video")
    return ap
