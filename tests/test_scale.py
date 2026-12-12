"""Unit test for monocular metric-scale recovery (robot/scale.py). Pure numpy -- runs locally
without a GPU or AI2-THOR:  python tests/test_scale.py   (or: pytest tests/)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from robot.scale import ScaleTracker, ground_plane_scale

H, FOV, N = 1.5, 90.0, 100        # camera height, FOV, image size
_F = (N / 2) / math.tan(math.radians(FOV) / 2)
_CY = N / 2


def _floor_depth(pitch_deg: float) -> np.ndarray:
    """Exact metric depth of a flat floor at height -H, camera pitched down by `pitch_deg`."""
    p = math.radians(pitch_deg)
    vs = np.arange(N)[:, None]
    ydir = (vs - _CY) / _F
    denom = math.sin(p) + ydir * math.cos(p)        # >0 where the ray strikes the floor
    col = np.where(denom > 0.05, H / np.maximum(denom, 1e-3), 3.0)   # (N,1)
    return np.broadcast_to(col, (N, N)).astype(np.float32).copy()    # -> (N,N)


def test_recovers_injected_scale_flat():
    gt = 2.1
    est = ground_plane_scale(_floor_depth(0.0) / gt, FOV, 0.0, H)
    assert est is not None and abs(est - gt) < 0.05


def test_recovers_injected_scale_tilted():
    gt = 2.1
    est = ground_plane_scale(_floor_depth(20.0) / gt, FOV, 20.0, H)
    assert est is not None and abs(est - gt) < 0.1


def test_none_when_no_floor_visible():
    # All depth in the upper half / no downward rays -> not enough floor pixels.
    d = np.full((N, N), 3.0, np.float32)
    d[N // 2:, :] = np.nan
    assert ground_plane_scale(d, FOV, 0.0, H) is None


def test_countertop_in_view_is_not_taken_for_the_floor():
    """Regression: a counter filling most of the lower image used to double every distance."""
    gt = 0.45
    floor = _floor_depth(0.0)
    d = np.where(np.arange(N)[:, None] < 72, 3.0, floor)          # far wall, then floor ...
    d[60:, :70] = (floor * (H - 0.9) / H)[60:, :70]               # ... and a 0.9 m counter on the left
    est = ground_plane_scale(d.astype(np.float32) / gt, FOV, 0.0, H)
    assert est is not None and abs(est / gt - 1) < 0.1, est


def test_tracker_ignores_counter_only_frames():
    t = ScaleTracker(default=1.0)
    for est in (0.45, 1.1, 0.44, None, 1.2, 0.46, 1.1):           # 1.1-1.2 = counter taken for floor
        out = t.update(est)
        assert 0.4 < out < 0.5, out


if __name__ == "__main__":
    test_countertop_in_view_is_not_taken_for_the_floor()
    test_tracker_ignores_counter_only_frames()
    test_recovers_injected_scale_flat()
    test_recovers_injected_scale_tilted()
    test_none_when_no_floor_visible()
    print("OK: all scale tests pass")
