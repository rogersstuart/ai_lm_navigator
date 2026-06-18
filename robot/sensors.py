"""Hardware-abstracted sensor source.

The mapping/planning/control stack consumes ONLY a `Frame` (rgb + depth + pose + intrinsics),
so the same code runs against AI2-THOR (sim) and a real Pi-5 robot (Picamera2 + IMU/encoders)
by swapping the implementation.

STAGE 1 uses AI2-THOR's ground-truth depth as a reliable stand-in so we can validate the map
-> plan -> drive pipeline first. STAGE 2 replaces the `depth` field with a neural monocular
depth estimate (Depth-Anything V2) to mirror what the Pi runs on the Hailo HAT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, fov_deg: float) -> "Intrinsics":
        # AI2-THOR's `fieldOfView` is the VERTICAL fov. With square frames fx == fy, so the
        # H/V distinction is moot here; documented in case non-square frames are ever used.
        f = (height / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        return cls(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0)


@dataclass
class Pose:
    """Ground-plane pose in Unity world coords (x right, z forward; yaw about +y)."""
    x: float
    z: float
    yaw_deg: float
    cam_height: float          # camera height above the floor, metres
    pitch_deg: float = 0.0     # AI2-THOR cameraHorizon (+ = looking DOWN)


@dataclass
class Frame:
    rgb: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float metres
    pose: Pose
    intr: Intrinsics
    meta: dict = field(default_factory=dict)   # raw THOR metadata (objects, etc.)


class ThorSensorSource:
    """Wraps an AI2-THOR Controller as a SensorSource. Build the Controller with
    `renderDepthImage=True` so `event.depth_frame` is populated."""

    def __init__(self, controller, cam_height: float = 1.576) -> None:
        self.c = controller
        self.cam_height = cam_height
        e = controller.last_event
        h, w = e.frame.shape[:2]
        fov = float(e.metadata.get("fov", 90.0))  # the project builds with fieldOfView=90
        self.intr = Intrinsics.from_fov(w, h, fov)

    def read(self) -> Frame:
        e = self.c.last_event
        if e.depth_frame is None:
            raise RuntimeError("Controller must be built with renderDepthImage=True "
                               "(no depth_frame on the event).")
        ag = e.metadata["agent"]
        pose = Pose(
            x=ag["position"]["x"], z=ag["position"]["z"],
            yaw_deg=ag["rotation"]["y"], cam_height=self.cam_height,
            pitch_deg=float(ag.get("cameraHorizon", 0.0)),
        )
        return Frame(
            rgb=np.asarray(e.frame),
            depth=np.asarray(e.depth_frame, dtype=np.float32),
            pose=pose, intr=self.intr, meta=e.metadata,
        )
