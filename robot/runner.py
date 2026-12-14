"""Shared entry-point plumbing so navigator.py / map_demo.py / goto_demo.py behave the same:
one AI2-THOR controller builder, one video writer, and one common set of CLI switches.
"""

from __future__ import annotations

import argparse
import math


def build_controller(scene: str, width: int, height: int, depth: bool = False, fov: int = 90,
                     sim: str = "auto"):
    """Build the simulator: AI2-THOR (headless CloudRendering on Colab/GPU box) or the same rooms in
    MuJoCo (local, see robot/mujoco_sim.py). `depth=True` exposes the simulator's TRUE depth as
    event.depth_frame -- only for oracle runs and for scoring the depth model."""
    if sim == "auto":                      # AI2-THOR ships no ARM build
        import platform
        sim = "mujoco" if platform.machine().lower() in ("aarch64", "arm64") else "thor"
    if sim == "mujoco":
        from robot.mujoco_sim import MujocoController
        return MujocoController(scene, width, height, fieldOfView=fov, renderDepthImage=depth)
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


_MOVE_ACTIONS = {"MoveAhead": 0.25, "MoveBack": 0.25}
_TURN_ACTIONS = {"RotateLeft": 30.0, "RotateRight": 30.0}


class Recorder:
    """Steps the controller and collects RGB frames. With smooth=True, MoveAhead/Rotate are
    sub-divided into `substeps` smaller actions (each rendered) so the video shows continuous
    motion instead of one frame per 0.25 m / 30 deg jump -- i.e. watchable 24fps."""

    def __init__(self, smooth: bool = False, substeps: int = 6) -> None:
        self.frames: list = []
        self.smooth = smooth
        self.substeps = max(1, substeps)
        self.path_len = 0.0                      # total ground-truth distance travelled (for SPL)
        self._last_pos = None
        # If set to fn(rgb)->composite, emit ONE diagnostic composite per action (instead of the
        # raw sub-stepped frames). Set by --debug to record a debug reel. See robot/debugview.py.
        self.debug_compose = None
        # The app: `show(**{name: rgb})` gets the pictures the robot works from, `look(rgb)` is called
        # with every camera picture, and with keep=False no frames are kept here (it films by itself).
        self.show, self.look, self.keep = None, None, True

    def _track(self, controller, e):
        p = controller.last_event.metadata["agent"]["position"]
        cur = (p["x"], p["z"])
        if self._last_pos is not None:
            self.path_len += math.hypot(cur[0] - self._last_pos[0], cur[1] - self._last_pos[1])
        self._last_pos = cur
        return e

    def _emit(self, sub_frames, last_event):
        if self.look is not None:
            self.look(last_event.frame)
        if self.debug_compose is not None:
            self.frames.append(self.debug_compose(last_event.frame))   # one composite per action
        elif self.keep:
            self.frames.extend(sub_frames)

    def capture(self, controller):
        """Record the current frame without stepping."""
        self._emit([controller.last_event.frame], controller.last_event)
        return controller.last_event

    def step(self, controller, action: str, **kw):
        sub = []
        if self.smooth and action in _MOVE_ACTIONS:
            mag = kw.pop("moveMagnitude", _MOVE_ACTIONS[action]) / self.substeps
            e = None
            for _ in range(self.substeps):
                e = controller.step(action=action, moveMagnitude=mag, **kw)
                sub.append(e.frame)
                if not e.metadata["lastActionSuccess"]:
                    break                       # hit a wall partway -> stop sub-stepping
        elif self.smooth and action in _TURN_ACTIONS:
            deg = kw.pop("degrees", _TURN_ACTIONS[action]) / self.substeps
            e = None
            for _ in range(self.substeps):
                e = controller.step(action=action, degrees=deg, **kw)
                sub.append(e.frame)
        else:
            e = controller.step(action=action, **kw)
            sub.append(e.frame)
        self._emit(sub, e)
        return self._track(controller, e)


def make_depth_source(name: str, scale="ground"):
    """'thor' -> ground-truth oracle; 'neural' -> Depth-Anything V2 (what the Pi runs).
    `scale` is "ground" (recover per-frame from the floor) or a fixed float."""
    from robot.depth import NeuralDepth, ThorDepth
    if name != "neural":
        return ThorDepth()
    try:
        scale = float(scale)            # "2.1" -> 2.1; "ground" stays a string
    except (TypeError, ValueError):
        pass
    return NeuralDepth(scale=scale)


def add_depth_arg(ap) -> None:
    ap.add_argument("--depth", choices=["neural", "thor"], default="neural",
                    help="neural=Depth-Anything V2 on the camera image; thor=the simulator's true "
                         "depth (refused by --brain vision: GPT only gets depth from a model)")
    ap.add_argument("--depth-scale", default="ground",
                    help="--depth neural scale: 'ground' (camera-height floor recovery) or a float")


def add_localize_arg(ap) -> None:
    ap.add_argument("--localize", action="store_true",
                    help="estimate pose via EKF odometry (drifts) instead of ground truth (Stage 3)")
    ap.add_argument("--odom-noise", type=float, default=0.03,
                    help="relative wheel/gyro odometry noise for --localize")
    ap.add_argument("--vo", action="store_true",
                    help="fuse monocular visual odometry into the EKF (CPU/OpenCV; needs --localize)")


def add_objects_arg(ap) -> None:
    ap.add_argument("--objects", choices=["thor", "vlm"], default="thor",
                    help="object perception for --brain ranker only (the vision brain does its own): "
                         "thor=ground-truth oracle, vlm=OpenAI vision (real)")


def add_brain_arg(ap) -> None:
    ap.add_argument("--brain", choices=["poi", "vision", "ranker"], default="poi",
                    help="poi=GPT pins places worth checking, the robot visits them by itself; "
                         "vision=GPT sees the camera frames + top-down map and picks every action; "
                         "ranker=older text-only landmark ranking + scripted search")


def add_goal_arg(ap) -> None:
    ap.add_argument("--goal", choices=["identify", "reach", "grab"], default="identify",
                    help="identify=finish when the target is found and positively identified; "
                         "reach=--brain vision also walks up to within 1.5 m of it; "
                         "grab=walk up and pick it up (MuJoCo only)")


def make_object_source(name: str, model: str | None = None):
    """'thor' -> ground-truth oracle (sim stand-in); 'vlm' -> OpenAI vision recognition."""
    from robot.perception import ThorObjects, VLMObjects
    return VLMObjects(model=model) if name == "vlm" else ThorObjects()


def make_localizer(controller, enabled, noise: float = 0.03, vo: bool = False):
    """Build an EKF localizer seeded at the agent's start pose, or None for ground-truth pose.
    `enabled`: True, or {"seed": n} for the more realistic wheels + gyro model (odometry.WheelsAndImu).
    With vo=True, fuse monocular visual odometry to curb wheel-slip + gyro-bias drift."""
    controller.on_step = None
    if not enabled:
        return None
    from robot.odometry import WheelsAndImu
    from robot.estimator import EKF
    from robot.localizer import Localizer
    from robot.odometry import Odometry
    ag = controller.last_event.metadata["agent"]
    x, z, yaw = ag["position"]["x"], ag["position"]["z"], ag["rotation"]["y"]
    odom = WheelsAndImu(seed=enabled["seed"]) if isinstance(enabled, dict) else \
        Odometry(dist_noise=noise, ang_noise=noise, gyro_bias_std=noise * 0.17)
    visodom = None
    if vo:
        from robot.vo import VisualOdometry
        visodom = VisualOdometry()
    ekf = EKF(x, z, yaw)
    if isinstance(odom, WheelsAndImu):                # (how uncertain such hardware really leaves it)
        ekf = EKF(x, z, yaw, dist_var_per_m=2e-4, ang_var_per_rad=5e-5, yaw_drift_var_per_m=5e-6,
                  floor_pos=1e-6, floor_yaw=1e-7)
    loc = Localizer(odom, ekf, vo=visodom)
    # Encoders count all the time, not just when somebody looks: a turn and a move between two looks must not be
    # taken for one straight line (that alone put the robot up to 26 cm off).
    controller.on_step = None if vo else loc.observe
    loc.observe(x, z, yaw)       # start odometry HERE, or any motion before the first read is lost
    return loc


def common_parser(description: str) -> argparse.ArgumentParser:
    """Switches shared by every entry point. Scripts add their own extras on top."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--scene", default="FloorPlan10", help="iTHOR scene (kitchens: FloorPlan1-30)")
    ap.add_argument("--sim", choices=["auto", "thor", "mujoco"], default="auto",
                    help="auto = mujoco on ARM machines (no AI2-THOR build there), else thor")
    ap.add_argument("--target", default="Mug", help="target objectType")
    ap.add_argument("--width", type=int, default=640)   # small objects need pixels (mug ~6px@300)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--max-steps", type=int, default=60, help="max primitive steps")
    ap.add_argument("--video", default=None, help="write the run's frames here (.mp4 or .gif)")
    ap.add_argument("--fps", type=int, default=4,
                    help="video PLAYBACK rate only -- does NOT change the sim, motion, or frames")
    ap.add_argument("--smooth", action="store_true",
                    help="MOTION sub-stepping: render each move/turn as N sub-actions (independent "
                         "of --fps); makes the trajectory continuous, not the playback speed")
    ap.add_argument("--substeps", type=int, default=6, help="sub-steps per action when --smooth")
    ap.add_argument("--verbose", action="store_true",
                    help="print per-perception / per-approach-action diagnostics")
    ap.add_argument("--debug", action="store_true",
                    help="record a DIAGNOSTIC video (camera + map + path/goal/objects + status) "
                         "instead of the raw feed (use with --video)")
    ap.add_argument("--trace", default=None,
                    help="write a per-step machine-readable JSONL diagnostic trace here "
                         "(pose/map/target/objects/surfaces) for offline analysis")
    return ap
