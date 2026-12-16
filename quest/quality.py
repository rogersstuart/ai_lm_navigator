"""Shared stream settings. All sizes refer to one eye."""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2

PROFILES = {"smooth": (896, 90), "balanced": (1152, 92), "detail": (1536, 95)}
PROFILE = os.getenv("NAV_QUEST_PROFILE", "balanced")
SIZE, QUALITY = PROFILES[PROFILE]
encoders = ThreadPoolExecutor(max_workers=2, thread_name_prefix="eye")


def jpeg(rgb):
    if isinstance(rgb, bytes):
        return rgb
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


def encode(images):
    if len(images) == 1 or all(isinstance(img, bytes) for img in images):
        return [jpeg(img) for img in images]
    return list(encoders.map(jpeg, images))
