"""A lightweight stereo test card. No room, renderer, or GPU needed: python -m quest.check"""

import cv2
import numpy as np

from .server import serve
from .practice import PracticeRoom
from .quality import SIZE
from .simulator import Simulator, depth_image, DepthPreview


def card(label, shift):
    # Fixed random texture and known disparities make depth and eye routing easy to check.
    rng = np.random.default_rng(42)
    tile = rng.integers(0, 33, (320, 320, 1), dtype=np.uint8)
    im = cv2.resize(tile, (SIZE, SIZE))[:, :, None] + np.array([18, 29, 42], np.uint8)
    scale = SIZE/640
    def px(n):
        return round(n*scale)
    for x in range(0, 641, 40):
        cv2.line(im, (px(x), 0), (px(x), SIZE-1), (58, 70, 86))
        cv2.line(im, (0, px(x)), (SIZE-1, px(x)), (58, 70, 86))
    im = np.roll(im, -shift * px(12), 1)
    for i, (name, disparity, colour) in enumerate([
        ("0.6 m", 64, (255, 164, 89)), ("1.2 m", 32, (105, 225, 193)), ("2.4 m", 16, (123, 165, 255))
    ]):
        x = px(80 + 180 * i - shift * disparity)
        patch = rng.integers(0, 66, (260, 140), dtype=np.uint8)
        im[px(185):px(185)+px(260), x:x+px(140)] = np.array(colour) - cv2.resize(patch,(px(140),px(260)))[:,:,None]
        cv2.putText(im, name, (x+px(13), px(325)), cv2.FONT_HERSHEY_DUPLEX, scale, (17, 28, 43), px(2), cv2.LINE_AA)
    cv2.putText(im, "STEREO CHECK", (px(137), px(109)), cv2.FONT_HERSHEY_DUPLEX, 1.5*scale, (215, 225, 237), px(2), cv2.LINE_AA)
    cv2.putText(im, label, (px(177), px(551)), cv2.FONT_HERSHEY_DUPLEX, 1.15*scale, (215, 225, 237), px(2), cv2.LINE_AA)
    return im


class TestCard(Simulator):
    scene = "Test card"

    def __init__(self):
        self.robot, self._cache = PracticeRoom(), {}
        self.preview = DepthPreview()
        self.eyes = [card("LEFT EYE", 0), card("RIGHT EYE", 1)]
        self.views = {"eyes": self.eyes}
        self.depth = None
        self.x = self.yaw = self.pitch = 0

    def advance(self, drive, turn, tilt, dt):
        self.x += drive * dt
        self.yaw = (self.yaw + turn * 65 * dt) % 360
        self.pitch = min(60, max(-30, self.pitch + tilt * 45 * dt))
        return False

    def capture(self, view, depth, telemetry):
        if view == "god":
            r = self.robot
            images = [r.rgb(*eye, self.viewer.window[2] - self.viewer.window[0]) for eye in self.viewer.eyes]
            if depth:
                pair = None
                if self.preview.needs_pair():
                    pos, fwd, up = r._axes()
                    pair = [r.rgb(pos + offset * np.cross(fwd, up), fwd, up, size=256) for offset in (0, .12)]
                images.append(self.preview.update(pair, .12))
            return images, dict(x=r.x, z=r.z, yaw=r.yaw, pitch=r.horizon, lift=1.26, gap=0) if telemetry else {}
        if view not in self.views:
            self.views[view] = [card(view.upper() + suffix, eye) for eye, suffix in enumerate((" L", " R"))]
        images = self.views[view].copy()
        if depth:
            if self.depth is None:
                self.depth = depth_image(*self.eyes, .12)
            images.append(self.depth)
        data = dict(x=self.x, z=0, yaw=self.yaw, pitch=self.pitch, lift=1.26, gap=0) if telemetry else {}
        return images, data

    def close(self):
        self.preview.worker.shutdown()


if __name__ == "__main__":
    serve(TestCard, 8773)
