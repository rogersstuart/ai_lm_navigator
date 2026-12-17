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
    conf: np.ndarray = None    # (H, W) bool TRUST mask (True = trustworthy depth); None = all
    surface: np.ndarray = None  # (H, W) bool reflective-surface mask (mirror/window/glass); None = none
    meta: dict = field(default_factory=dict)   # raw THOR metadata (objects, etc.)
    low: list = None           # the low distance sensors at the same moment: [(place, directions, metres)] in the
    #                            robot's frame (right, forward, up); None = none (see MujocoController.floor_ranges)


class ThorSensorSource:
    """Wraps an AI2-THOR Controller as a SensorSource. Build the Controller with
    `renderDepthImage=True` so `event.depth_frame` is populated."""

    def __init__(self, controller, cam_height: float = 1.576, depth_source=None,
                 localizer=None) -> None:
        from robot.depth import ThorDepth
        self.c = controller
        self.cam_height = cam_height
        self.depth_source = depth_source or ThorDepth()   # swap for NeuralDepth (Stage 2)
        self.localizer = localizer                        # EKF pose estimate (Stage 3); None = GT
        e = controller.last_event
        h, w = e.frame.shape[:2]
        fov = float(e.metadata.get("fov", 90.0))  # the project builds with fieldOfView=90
        self.intr = Intrinsics.from_fov(w, h, fov)

    def tilt(self) -> float:
        """How far the head is tilted down, degrees (its servo says so)."""
        return float(self.c.last_event.metadata["agent"].get("cameraHorizon", 0.0))

    def pose_now(self) -> tuple[float, float, float]:
        """(x, z, yaw) of the robot by its own estimate, without taking a depth picture."""
        ag = self.c.last_event.metadata["agent"]
        x, z, yaw = ag["position"]["x"], ag["position"]["z"], ag["rotation"]["y"]
        if self.localizer is not None:
            self.localizer.observe(x, z, yaw)
            x, z, yaw = self.localizer.pose()
        return x, z, yaw

    def read(self, event=None) -> Frame:
        """The newest picture (or `event`'s) with its depth and where it was taken."""
        e = event or self.c.last_event
        depth, conf = self.depth_source.depth_and_conf(e)
        ag = e.metadata["agent"]
        gx, gz, gyaw = ag["position"]["x"], ag["position"]["z"], ag["rotation"]["y"]
        if self.localizer is not None:
            # GT only synthesizes odometry; the frame feeds optional visual odometry.
            self.localizer.observe(gx, gz, gyaw, rgb=e.frame, depth=depth, intr=self.intr)
            px, pz, pyaw = self.localizer.pose()
        else:
            px, pz, pyaw = gx, gz, gyaw
        pose = Pose(
            x=px, z=pz, yaw_deg=pyaw, cam_height=self.cam_height,
            pitch_deg=float(ag.get("cameraHorizon", 0.0)),
        )
        # The low sensors read NOW; an older event brings its own, if any (robot/keeper.py takes them with the picture).
        ranges = getattr(self.c, "floor_ranges", None)
        low = getattr(e, "low", None) if event is not None else ranges() if ranges is not None else None
        return Frame(
            rgb=np.asarray(e.frame),
            depth=depth, conf=conf,
            pose=pose, intr=self.intr, meta=e.metadata,
            low=low,
        )
