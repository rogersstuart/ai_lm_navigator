"""Pluggable depth source.

Stage 1 used AI2-THOR's ground-truth depth; the Pi will run a neural monocular depth net
(Depth-Anything V2 Small) on the Hailo HAT. Both implement `DepthSource` so the mapping stack
is byte-for-byte identical in sim and on hardware -- only the depth back-end swaps. THOR depth
stays available as an ORACLE for evaluating the neural estimate (eval/depth_eval.py).
"""

from __future__ import annotations

import numpy as np

from robot.scale import ScaleTracker, ground_plane_scale


class DepthSource:
    """Returns a metric depth map (H, W) float32 in metres for an AI2-THOR event."""

    def depth(self, event) -> np.ndarray:
        raise NotImplementedError

    def depth_and_conf(self, event):
        """Returns (depth, conf): conf is a bool (H,W) TRUST mask (True = trustworthy pixel).
        Default trusts everything; NeuralDepth overrides to reject reflective/transparent pixels."""
        d = self.depth(event)
        return d, np.ones(d.shape, dtype=bool)


class ThorDepth(DepthSource):
    """Ground-truth depth from AI2-THOR (oracle / Stage-1 stand-in). Needs the Controller built
    with renderDepthImage=True."""

    def depth(self, event) -> np.ndarray:
        if event.depth_frame is None:
            raise RuntimeError("Controller must be built with renderDepthImage=True "
                               "(no depth_frame on the event).")
        return np.asarray(event.depth_frame, dtype=np.float32)


class NeuralDepth(DepthSource):
    """Metric monocular depth via Depth-Anything V2 (Metric, Indoor, Small) on the RGB frame.

    Runs on the GPU in sim; the same architecture compiles to a Hailo .hef on the Pi, so the
    map is built the way the robot will build it. The model loads lazily (first depth() call)
    so importing this module -- and using ThorDepth -- stays cheap and torch-free.
    """

    def __init__(self,
                 model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
                 device=None, scale="ground", cam_height: float = 1.576,
                 max_range: float = 5.0) -> None:
        # `scale` recovers the unknown monocular metric scale:
        #   "ground" (default) -> per-frame from the floor + known camera height, the way a real
        #                         single-camera robot does it (see robot/scale.py). No constant.
        #   <float>            -> a fixed multiplier (e.g. 1.0 to inspect the raw model output).
        # `cam_height` is the camera's height above the floor -- a measured robot spec.
        self.model_id = model_id
        self.device = device
        self.scale = scale
        self.cam_height = cam_height
        self.max_range = max_range      # for the C4 implausibly-far reflection cue (match the grid)
        # 0.5 is only used until a floor is first seen: the model was trained on narrower lenses,
        # so with this 90 deg camera its raw distances come out roughly twice too long.
        self._tracker = ScaleTracker(default=0.5)
        self._pipe = None
        self._last = (None, None)       # (event, depth): the same frame is read several times

    def _ensure(self):
        if self._pipe is None:
            from robot import npu
            if self.device is None and self.model_id == npu.MODEL and npu.available():
                try:
                    self._pipe = _on_npu(npu.shared())
                    print(f"[NeuralDepth] {self.model_id} on the NPU")
                    return self._pipe
                except (OSError, RuntimeError) as e:
                    print(f"[NeuralDepth] NPU not usable ({e}); using the CPU")
            import torch
            from transformers import pipeline
            if self.device is not None:
                dev = self.device
            else:
                dev = 0 if torch.cuda.is_available() else -1
            print(f"[NeuralDepth] loading {self.model_id} on device={dev} ...")
            self._pipe = pipeline("depth-estimation", model=self.model_id, device=dev)
        return self._pipe

    def depth(self, event) -> np.ndarray:
        if self._last[0] is not event:
            self._last = (event, self._predict(event))
        return self._last[1]

    def raw(self, rgb) -> np.ndarray:
        """Depth of any picture as the model gives it: right in its proportions, not in its scale."""
        from PIL import Image
        pipe = self._ensure()
        h, w = rgb.shape[:2]
        out = pipe(Image.fromarray(np.asarray(rgb)))
        # Metric models return metres in `predicted_depth`; fall back to `depth` if absent.
        d = out.get("predicted_depth", out.get("depth"))
        d = np.asarray(d, dtype=np.float32)
        d = np.squeeze(d)
        if d.shape != (h, w):                       # model res -> frame res (bilinear)
            d = np.asarray(Image.fromarray(d, mode="F").resize((w, h), Image.BILINEAR),
                           dtype=np.float32)
        return d

    def _predict(self, event) -> np.ndarray:
        d = self.raw(event.frame)
        if isinstance(self.scale, (int, float)):
            return d * float(self.scale)

        # "ground": recover metric scale from the floor + known camera height, every frame.
        fov = float(event.metadata.get("fov", 90.0))
        pitch = float(event.metadata["agent"].get("cameraHorizon", 0.0))
        return d * self._tracker.update(ground_plane_scale(d, fov, pitch, self.cam_height))

    def depth_and_conf(self, event):
        """Metric depth + a reflection/confidence TRUST mask (classical CV; no extra net)."""
        d = self.depth(event)
        conf = confidence_mask(np.asarray(event.frame), d, max_range=self.max_range)
        return d, conf


def _on_npu(helper):
    """Same steps as the transformers pipeline, with the network itself on the NPU (robot/npu.py)."""
    import torch
    from PIL import Image
    from robot import npu
    side, spare = 518, None

    def depth(small):
        """The helper can die (the NPU takes only a few programs at a time): start it again, and if that
        does not help either, do without."""
        nonlocal helper
        for _ in range(2):
            try:
                return helper.depth(small)
            except (OSError, RuntimeError) as e:
                print(f"[NeuralDepth] {e}; restarting it")
                try:
                    helper = npu.shared()
                except (OSError, RuntimeError):
                    break
        return None

    def run(image):
        nonlocal spare
        if spare is not None:
            return spare(image)
        small = np.asarray(image.convert("RGB").resize((side, side), Image.BICUBIC))
        d = depth(small)
        if d is None:
            print("[NeuralDepth] NPU not usable any more; using the CPU")
            from transformers import pipeline
            spare = pipeline("depth-estimation", model=npu.MODEL, device=-1)
            return spare(image)
        d = torch.from_numpy(d)[None, None]
        size = (image.height, image.width)
        return {"predicted_depth": torch.nn.functional.interpolate(d, size=size, mode="bicubic",
                                                                   align_corners=False)[0, 0].numpy()}
    return run


# --- reflection / confidence mask (classical cues; see plan Part 1) ----------------------------

def _boxblur(a: np.ndarray, rad: int) -> np.ndarray:
    """Mean over a (2*rad+1)^2 window via an integral image (vectorized, NumPy-only)."""
    ii = np.cumsum(np.cumsum(a.astype(np.float64), axis=0), axis=1)
    ii = np.pad(ii, ((1, 0), (1, 0)))
    h, w = a.shape
    y0 = np.clip(np.arange(h) - rad, 0, h)[:, None]
    y1 = np.clip(np.arange(h) + rad + 1, 0, h)[:, None]
    x0 = np.clip(np.arange(w) - rad, 0, w)[None, :]
    x1 = np.clip(np.arange(w) + rad + 1, 0, w)[None, :]
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return (s / np.maximum((y1 - y0) * (x1 - x0), 1)).astype(np.float32)


def _dilate(mask: np.ndarray) -> np.ndarray:
    """4-neighbour binary dilation (grow `True` by 1 px) via shifted ORs -- despeckle + bleed."""
    m = mask.copy()
    m[1:, :] |= mask[:-1, :]; m[:-1, :] |= mask[1:, :]
    m[:, 1:] |= mask[:, :-1]; m[:, :-1] |= mask[:, 1:]
    return m


def confidence_mask(rgb: np.ndarray, depth: np.ndarray, max_range: float = 5.0) -> np.ndarray:
    """Per-pixel TRUST mask (True = trustworthy). Rejects likely reflective/transparent depth from
    physically-motivated classical cues (Part 1): C1 specular highlights, C2 low-texture bright
    regions (windows/mirrors), C3 depth-edge without an RGB edge (fictitious reflected geometry),
    C4 implausibly-far returns. Thresholds are frame percentiles so they track auto-exposure."""
    rgb = np.asarray(rgb).astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    I = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    S = np.where(mx > 1, (mx - mn) / np.maximum(mx, 1.0) * 255.0, 0.0)   # HSV saturation (0..255)

    c1 = (mx > 240) & (S < 40)                                           # specular: bright, white-ish
    grad = (np.abs(np.diff(I, axis=1, prepend=I[:, :1]))
            + np.abs(np.diff(I, axis=0, prepend=I[:1, :])))             # RGB gradient (texture)
    tex = _boxblur(grad, 4)
    c2 = (tex < np.percentile(tex, 15)) & (I > 170.0)                    # low-texture + bright
    dedge = (np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
             + np.abs(np.diff(depth, axis=0, prepend=depth[:1, :])))    # depth discontinuity
    c3 = (dedge > np.percentile(dedge, 90)) & (grad < np.percentile(grad, 40))
    c4 = depth > 1.2 * max_range                                         # mirror "virtual room"
    bad = _dilate(c1 | c2 | c3 | c4)                                     # +1 px bleed/despeckle
    return ~bad
