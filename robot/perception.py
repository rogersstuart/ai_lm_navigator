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

from robot.geometry import pixel_to_world


@dataclass
class Detection:
    label: str
    world_xz: tuple[float, float]
    distance: float
    bearing_deg: float          # relative to the agent heading (+ = right)


def _bearing(pose, wx: float, wz: float) -> float:
    return (math.degrees(math.atan2(wx - pose.x, wz - pose.z)) - pose.yaw_deg + 180) % 360 - 180


class ObjectSource:
    def detect(self, frame) -> list:
        raise NotImplementedError


class ThorObjects(ObjectSource):
    """Ground-truth oracle: the visible objects from THOR metadata (sim stand-in for a detector)."""

    def detect(self, frame) -> list:
        out, pose = [], frame.pose
        for o in frame.meta.get("objects", []):
            if not o.get("visible"):
                continue
            wx, wz = o["position"]["x"], o["position"]["z"]
            out.append(Detection(o["objectType"], (wx, wz),
                                 math.hypot(wx - pose.x, wz - pose.z), _bearing(pose, wx, wz)))
        return out


class VLMObjects(ObjectSource):
    """Cloud vision-LLM recognition (OpenAI), localized by back-projecting the reported image
    point through the depth map. The deployable, RGB-only perception path."""

    def __init__(self, model: str | None = None, client=None) -> None:
        from openai import OpenAI
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self.client = client or OpenAI()

    def detect(self, frame) -> list:
        prompt = (
            "You are a robot's vision system. List the distinct, navigation-relevant objects you "
            "can see (appliances, furniture, and small objects like a mug). For EACH, give a short "
            "label and its approximate center as normalized image coordinates x,y in [0,1] "
            "(x: 0=left..1=right, y: 0=top..1=bottom). Reply STRICT JSON: "
            '{"objects":[{"label":"Mug","x":0.5,"y":0.6}, ...]}.')
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(frame.rgb)}",
                                   "detail": "low"}}]}],
                response_format={"type": "json_object"})
            objs = json.loads(resp.choices[0].message.content or "{}").get("objects", [])
        except Exception:
            return []
        h, w = frame.depth.shape
        out = []
        for o in objs:
            try:
                ui = int(min(max(float(o["x"]) * w, 0), w - 1))
                vi = int(min(max(float(o["y"]) * h, 0), h - 1))
            except (KeyError, ValueError, TypeError):
                continue
            d = float(frame.depth[vi, ui])
            if not (0.1 < d < 8.0):
                continue
            wx, _, wz = pixel_to_world(ui, vi, d, frame.pose, frame.intr)
            out.append(Detection(str(o.get("label", "?")), (wx, wz),
                                 math.hypot(wx - frame.pose.x, wz - frame.pose.z),
                                 _bearing(frame.pose, wx, wz)))
        return out


def _jpeg_b64(rgb) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb)).save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()
