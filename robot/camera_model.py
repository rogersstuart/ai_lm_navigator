"""What a real camera does to a picture: the robot's cameras are small Raspberry Pi modules, not perfect renderers.

The renderer gives an ideal picture. A real one has gone through a lens, a sensor and the camera's own processing:

  lens       softer towards the corners, colour fringes at the edges (lateral chromatic aberration), darker corners
             (what lens-shading correction leaves), and for the fixed-focus hand camera, depth of field
  sensor     a limited number of pixels (a zoomed crop past them is soft and grainy, as digital zoom is), photon and
             read noise (grainy in the dark, cleaner when many pixels are binned into one), a colour mosaic (Bayer)
             that has to be filled in, highlights that clip
  processing auto exposure and auto white balance (each a little off), muted colours, sharpening with its halos

Lens distortion is left out on purpose: a real robot calibrates its cameras and straightens every picture before
using it; what straightening leaves (soft corners) is in. Motion blur too: the robot takes its pictures standing still.
The simulator's exact depth is used for one thing here, blurring what is out of focus; it never leaves this module.

Cameras: head = two Camera Module 3-like 12 MP sensors (IMX708, 1.4 um, autofocus) of which a square 2592 px is used;
the zoom is a crop of the same sensor. Hand = a small 5 MP fixed-focus module (OV5647-like), square 1944 px,
focused at 25 cm.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Camera:
    name: str
    native: int                    # sensor pixels across the whole (square) picture
    blur: float                    # lens softness in the middle, Gaussian sigma in sensor pixels
    edge: float                    # how much softer in the corners (1 = twice)
    corner: float                  # brightness left in the corners after lens-shading correction
    fringe: float                  # lateral chromatic aberration: red magnified by this much more than blue
    white: float                   # electrons a sensor pixel collects from white, at the usual indoor exposure
    read: float                    # read noise, electrons
    saturation: float              # colour the processing keeps
    sharpen: float                 # unsharp-mask strength of the processing
    focus: float | None = None     # metres; None = autofocus (sharp where it looks)
    f_number: float = 2.0
    pitch: float = 1.4e-6          # metres per sensor pixel
    fov: float = 90.0
    ev: float = 0.0                # auto exposure: correction it has arrived at so far (stops)
    wb: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))   # auto white balance, as it is off

    def reset(self, rng) -> None:
        """A new room: exposure starts where it was left, white balance is off by a few per cent its own way."""
        self.ev = 0.0
        self.wb = np.array([1 + rng.normal(0, 0.03), 1.0, 1 + rng.normal(0, 0.03)], np.float32)

    def picture(self, img, rng, window=(0.0, 0.0, 1.0, 1.0), depth=None, meter=True) -> np.ndarray:
        """The rendered `img` (uint8 RGB) as this camera would deliver it. `window`: the part of the whole picture it
        shows (a crop); `depth`: metres for each pixel (for depth of field); `meter`: let this picture steer auto
        exposure (a crop or the second camera of a pair does not: they share the first one's settings)."""
        out_h, out_w = img.shape[:2]
        share = window[2] - window[0]
        scale = self.native * share / out_w            # sensor pixels in one picture pixel
        work = img
        if scale < 1.0:                               # zoomed past the sensor: only so many pixels are there
            w = max(16, round(self.native * share))
            h = max(16, round(w * out_h / out_w))
            work = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            if depth is not None:
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            s = 1.0
        else:
            s = scale
        lin = np.take(_DECODE, work)
        H, W = lin.shape[:2]
        window = tuple(float(v) for v in window)
        cx, cy, r2, weight = _where(H, W, window)

        # --- lens ---
        if depth is not None and self.focus is not None:
            lin = self._depth_of_field(lin, depth, s)
        lin, softer = _blur(lin, self.blur / s), _blur(lin, self.blur * (1 + self.edge) / s)
        if softer is not lin:                         # (too small to matter at a low resolution)
            softer -= lin
            softer *= r2
            lin += softer                             # (softer towards the corners)
        lin = self._fringes(lin, cx, cy, W / (2 * share))

        # --- exposure and white balance ---
        if meter:
            grey = float((lin[::4, ::4].mean(-1) * weight).sum() / weight.sum())        # (centre-weighted)
            want = math.log2(0.18 / max(grey, 1e-4))
            want = float(np.clip(want, -1.5, 1.5))      # (it was already about right: the renderer exposes too)
            self.ev += 0.7 * (want - self.ev) + rng.normal(0, 0.08)
            self.wb *= np.exp(rng.normal(0, 0.004, 3)).astype(np.float32)
        lin *= _shade(H, W, tuple(window), self.corner)               # darker corners
        lin *= (2 ** self.ev) * self.wb

        # --- sensor ---
        lin = self._sensor(lin, rng, s)

        # --- processing ---
        k = self.saturation
        lin = cv2.transform(lin, (k * np.eye(3) + (1 - k) / 3).astype(np.float32))     # muted colours
        np.clip(lin, 0, 1, out=lin)
        lin *= 4095
        out = _ENCODE[lin.astype(np.int16)]
        radius = max(0.7, 1.0 / s)
        out = cv2.addWeighted(out, 1 + self.sharpen, cv2.GaussianBlur(out, (0, 0), radius), -self.sharpen, 0)
        if out.shape[:2] != (out_h, out_w):
            out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return out

    def _sensor(self, lin, rng, s):
        """Photons and read noise per colour, the colour mosaic, and clipping. `s`: sensor pixels per picture pixel
        (binned together: less noise; one pixel per picture pixel: the mosaic shows)."""
        if s < 1.6:
            # One colour per sensor pixel (RGGB), noise on each, then filled in again.
            h, w = lin.shape[:2]
            mosaic = np.empty((h, w), np.float32)
            mosaic[0::2, 0::2] = lin[0::2, 0::2, 0]
            mosaic[0::2, 1::2] = lin[0::2, 1::2, 1]
            mosaic[1::2, 0::2] = lin[1::2, 0::2, 1]
            mosaic[1::2, 1::2] = lin[1::2, 1::2, 2]
            e = np.clip(mosaic, 0, None) * self.white
            e = e + _noise(rng, e.shape) * np.sqrt(e + self.read ** 2)
            raw = np.clip(e / self.white, 0, 1)
            full = cv2.cvtColor((raw * 65535).astype(np.uint16), cv2.COLOR_BayerBG2RGB)   # (OpenCV's name for RGGB)
            return full.astype(np.float32) / 65535
        share = np.array([0.25, 0.5, 0.25], np.float32) * s * s       # sensor pixels of each colour in one pixel
        e = np.maximum(lin, 0, out=lin)
        e *= self.white * share                       # electrons
        noise = e + share * self.read ** 2
        np.sqrt(noise, out=noise)
        noise *= _noise(rng, e.shape)
        e += noise
        e /= self.white * share
        return np.clip(e, 0, 1, out=e)

    def _fringes(self, lin, cx, cy, half):
        """Red a little larger than green, blue a little smaller, growing towards the edges."""
        if not self.fringe:
            return lin
        h, w = lin.shape[:2]
        u, v = _grid(h, w)
        r, g, b = cv2.split(lin)
        k = np.float32(self.fringe / 2 * half)        # (OpenCV takes 32-bit maps only)
        r = cv2.remap(r, u - cx * k, v - cy * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        b = cv2.remap(b, u + cx * k, v + cy * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return cv2.merge([r, g, b])

    def _depth_of_field(self, lin, depth, s):
        """Blur by how far each point is from the focus: circle of confusion = aperture x focal length x |1/focus -
        1/distance| (thin lens), in picture pixels."""
        f = self.native * self.pitch / 2 / math.tan(math.radians(self.fov) / 2)
        d = np.where(np.isfinite(depth) & (depth > 0.01), depth, 10.0)
        coc = (f / self.f_number) * f * np.abs(1 / self.focus - 1 / d) / self.pitch / s     # diameter
        sigma = coc / 2.5
        levels = [0.0, 0.7, 1.5, 3.0, 6.0]
        if sigma.max() < 0.35:
            return lin
        blurred = [lin] + [_blur(lin, v) for v in levels[1:]]
        out = np.zeros_like(lin)
        sigma = np.clip(sigma, 0, levels[-1])
        for a, b, la, lb in zip(levels, levels[1:], blurred, blurred[1:]):
            t = ((sigma - a) / (b - a))[..., None]
            inside = ((sigma >= a) & (sigma <= b))[..., None]
            out = np.where(inside, la + (lb - la) * np.clip(t, 0, 1), out)
        return out


_DECODE = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)               # sRGB-ish <-> linear light
_ENCODE = (np.linspace(0, 1, 4096) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


@functools.lru_cache(maxsize=32)
def _where(h, w, window):
    """Where each pixel is in the whole picture (-1..1), how far out (r2: 1 = a corner), and a centre weight for
    exposure metering (on every 4th pixel)."""
    share = window[2] - window[0]
    X = window[0] + (np.arange(w, dtype=np.float32) + 0.5) / w * share
    Y = window[1] + (np.arange(h, dtype=np.float32) + 0.5) / h * (window[3] - window[1])
    cx, cy = np.meshgrid(2 * X - 1, 2 * Y - 1)
    r2 = ((cx * cx + cy * cy) / 2)[..., None]
    return cx, cy, r2, np.exp(-2 * r2[::4, ::4, 0])


@functools.lru_cache(maxsize=32)
def _shade(h, w, window, corner):
    return 1 - (1 - corner) * _where(h, w, window)[2]


@functools.lru_cache(maxsize=8)
def _grid(h, w):
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


_BANK = None


def _noise(rng, shape):
    """Standard normal noise of `shape`: a piece of a bank made once, from a random place in it (drawing 1.2 million
    fresh numbers for every picture took longer than all the rest)."""
    global _BANK
    if _BANK is None:
        _BANK = np.random.default_rng(12345).standard_normal((1400, 1400, 3), dtype=np.float32)
    h, w = shape[:2]
    if h > 1400 or w > 1400:
        return rng.standard_normal(shape, dtype=np.float32)
    y, x = rng.integers(0, 1401 - h), rng.integers(0, 1401 - w)
    piece = _BANK[y:y + h, x:x + w]
    return piece if len(shape) == 3 else piece[..., int(rng.integers(3))]


def _blur(img, sigma):
    if sigma < 0.3:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def head_camera() -> Camera:
    return Camera("head", native=2592, blur=0.8, edge=1.0, corner=0.75, fringe=0.0015, white=2500.0, read=2.0,
                  saturation=0.88, sharpen=0.5)


def hand_camera() -> Camera:
    return Camera("hand", native=1944, blur=1.0, edge=1.5, corner=0.65, fringe=0.0025, white=1800.0, read=3.0,
                  saturation=0.82, sharpen=0.6, focus=0.25, f_number=2.0)
