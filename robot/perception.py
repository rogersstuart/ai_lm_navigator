"""Object perception -- the robot's "eyes": recognize and locate objects from the camera.

`ObjectSource.detect(frame) -> list[Detection]`. Two impls mirror the depth/pose staging:
- ThorObjects: ground-truth oracle from THOR metadata (sim stand-in to test the reasoning loop).
- VLMObjects: a cloud vision-LLM (OpenAI) recognizes objects in the RGB frame; each is localized
  by back-projecting its image point through the depth map -> world position. This is the
  deployable path (the same cloud call on the Pi). Recognition is cloud, so it runs identically
  in sim and on hardware, and can be throttled (it need not run every step). Only ONE on-device
  network (depth) is needed; recognition is offloaded -- see project memory on the one-net budget.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from dataclasses import dataclass

import numpy as np

from robot.geometry import floor_intersection, pixel_to_world


@dataclass
class Detection:
    label: str
    world_xz: tuple[float, float]
    distance: float
    bearing_deg: float          # relative to the agent heading (+ = right)
    image_cx: float = 0.5       # normalized horizontal image position (0=left,1=right) -- for IBVS
    image_area: float | None = None  # normalized bbox area (closeness proxy); None for the oracle
    bearing_world: float | None = None  # ABSOLUTE world bearing of the ray (reliable; for triangulation)
    box: list | None = None     # normalized [x0,y0,x1,y1] image bbox (for the debug overlay)


def _bearing(pose, wx: float, wz: float) -> float:
    return (math.degrees(math.atan2(wx - pose.x, wz - pose.z)) - pose.yaw_deg + 180) % 360 - 180


def localize_box(box, label: str, frame) -> Detection | None:
    """Place a normalized [x0,y0,x1,y1] image box in the world. None if the box is malformed.

    Uses foreground depth from TRUSTED pixels only (reflective pixels are rejected -> no phantom
    range). The world position is only PROVISIONAL: ObjectMemory refines it by triangulating the
    reliable bearing across views. Depth-free fallbacks: floor-support ray-cast (object on the
    floor), else a nominal range along the bearing."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (ValueError, TypeError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    h, w = frame.depth.shape
    u0, u1 = sorted((int(min(max(x0, 0), 1) * (w - 1)), int(min(max(x1, 0), 1) * (w - 1))))
    v0, v1 = sorted((int(min(max(y0, 0), 1) * (h - 1)), int(min(max(y1, 0), 1) * (h - 1))))
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    region = frame.depth[v0:v1 + 1, u0:u1 + 1]
    ok = (region > 0.1) & (region < 8.0) & np.isfinite(region)
    if frame.conf is not None:
        ok = ok & frame.conf[v0:v1 + 1, u0:u1 + 1].astype(bool)
    bw_deg = frame.pose.yaw_deg + math.degrees(math.atan2(uc - frame.intr.cx, frame.intr.fx))
    if ok.sum() >= 5:
        wx, _, wz = pixel_to_world(uc, vc, float(np.percentile(region[ok], 20)),
                                   frame.pose, frame.intr)
    else:
        fi = floor_intersection(uc, v1, frame.pose, frame.intr)
        if fi is not None and math.hypot(fi[0] - frame.pose.x, fi[1] - frame.pose.z) < 8.0:
            wx, wz = fi
        else:                                          # nominal 2 m along the (reliable) bearing
            bw = math.radians(bw_deg)
            wx, wz = frame.pose.x + 2.0 * math.sin(bw), frame.pose.z + 2.0 * math.cos(bw)
    return Detection(label, (wx, wz), math.hypot(wx - frame.pose.x, wz - frame.pose.z),
                     _bearing(frame.pose, wx, wz), image_cx=uc / max(w - 1, 1),
                     image_area=((u1 - u0 + 1) * (v1 - v0 + 1)) / float(w * h),
                     bearing_world=bw_deg, box=[x0, y0, x1, y1])


class ObjectSource:
    def detect(self, frame, target: str | None = None):
        """Returns (detections, surfaces): surfaces are reflective/transparent regions
        [{"kind": str, "box": [x0,y0,x1,y1]}] to wall off the map (mirror/window/glass)."""
        raise NotImplementedError


class ThorObjects(ObjectSource):
    """Ground-truth oracle: the visible objects from THOR metadata (sim stand-in for a detector)."""

    def detect(self, frame, target: str | None = None):
        out, pose = [], frame.pose
        for o in frame.meta.get("objects", []):
            if not o.get("visible"):
                continue
            wx, wz = o["position"]["x"], o["position"]["z"]
            bearing = _bearing(pose, wx, wz)
            cx = min(max(0.5 + bearing / 90.0, 0.0), 1.0)   # bearing -> image x (90deg HFOV)
            out.append(Detection(o["objectType"], (wx, wz),
                                 math.hypot(wx - pose.x, wz - pose.z), bearing, image_cx=cx,
                                 bearing_world=math.degrees(math.atan2(wx - pose.x, wz - pose.z))))
        return out, []                                       # oracle: GT depth, no reflections


class VLMObjects(ObjectSource):
    """Cloud vision-LLM recognition (OpenAI), localized by back-projecting the reported image
    point through the depth map. The deployable, RGB-only perception path."""

    def __init__(self, model: str | None = None, client=None) -> None:
        from openai import OpenAI
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self.client = client or OpenAI()
        self._failures = 0

    def detect(self, frame, target: str | None = None):
        # Target-aware: the THOR object type (e.g. "Mug") may not match the object's APPEARANCE
        # (FloorPlan10's mug looks like a plain cup/glass). Tell the VLM what we seek so it
        # localizes it under any look and labels it with the canonical target name we match on.
        tline = ""
        if target:
            tline = (f' If the actual {target} is genuinely visible, label it exactly "{target}" '
                     f'even if a more generic name would also fit (e.g. "cup" for a mug). But do '
                     f'NOT apply the label "{target}" to a DIFFERENT kind of object just because it '
                     f'is similar in shape or colour (e.g. a microwave or monitor is not a '
                     f'television) -- only use "{target}" if you are confident it really is one.')
        prompt = (
            "You are a robot's vision system. List the distinct, navigation-relevant objects you "
            "can see (appliances, furniture, and small objects like a mug)." + tline +
            " For EACH give a short label and a TIGHT bounding box as normalized [x0,y0,x1,y1] in "
            "[0,1] (x: 0=left..1=right, y: 0=top..1=bottom). ALSO, SEPARATELY, report any "
            "REFLECTIVE or TRANSPARENT surfaces -- mirrors, windows, glass doors, large glass "
            "panels -- as 'surfaces' (depth sensing fails on these; err toward INCLUDING them). "
            'Reply STRICT JSON: {"objects":[{"label":"Mug","box":[0.45,0.55,0.55,0.70]}, ...], '
            '"surfaces":[{"kind":"mirror","box":[0.0,0.1,0.3,0.8]}, ...]}.')
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(frame.rgb)}",
                                   "detail": "high"}}]}],
                response_format={"type": "json_object"})
            parsed = json.loads(resp.choices[0].message.content or "{}")
            objs = parsed.get("objects", [])
            surfaces = [s for s in parsed.get("surfaces", [])
                        if isinstance(s, dict) and "box" in s and _is_reflective(s.get("kind", ""))]
            self._failures = 0
        except Exception as e:                # tolerate a blip, but never go silently blind
            self._failures += 1
            print(f"[vlm] detection FAILED ({self._failures} in a row): {e!r}")
            if self._failures >= 3:
                raise
            return [], []
        out = []
        for o in objs:
            det = localize_box(o.get("box"), str(o.get("label", "?")), frame) \
                if isinstance(o, dict) else None
            if det is not None:
                out.append(det)
        return out, surfaces


def _is_reflective(kind) -> bool:
    """Only wall GENUINELY reflective/transparent surfaces. A glossy countertop/table/floor is
    already an obstacle (or floor) -- walling it at the surrounding-depth distance mis-places a
    wall and traps the robot, so exclude those even if the VLM calls them reflective."""
    k = str(kind).lower()
    if any(x in k for x in ("counter", "table", "floor", "cabinet", "wall", "stove", "sink")):
        return False
    return any(x in k for x in ("mirror", "window", "glass", "reflect", "metal"))


def surface_mask(surfaces, shape) -> np.ndarray:
    """Rasterize reflective-surface boxes into a bool (H,W) mask (True = reflective/transparent)."""
    h, w = shape
    m = np.zeros((h, w), dtype=bool)
    for s in surfaces or []:
        try:
            x0, y0, x1, y1 = (float(v) for v in s["box"])
        except (KeyError, ValueError, TypeError):
            continue
        u0, u1 = sorted((int(min(max(x0, 0), 1) * (w - 1)), int(min(max(x1, 0), 1) * (w - 1))))
        v0, v1 = sorted((int(min(max(y0, 0), 1) * (h - 1)), int(min(max(y1, 0), 1) * (h - 1))))
        m[v0:v1 + 1, u0:u1 + 1] = True
    return m


def _jpeg_b64(rgb) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb)).save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()
