"""True distances from two pictures: the arm moves its camera sideways by a known amount (stereo vision,
OpenCV's semi-global matching). Works wherever there is texture; on plain walls it says nothing.

`fit` then bends the depth model's picture to agree with those true distances. A depth network is right
about shapes but squashes far against near; that error is, for such networks, a straight line in 1/depth,
so two numbers per picture correct it. Standard practice for using them with metric data.
"""

from __future__ import annotations

import cv2
import numpy as np


def depth(left, right, pose_left, pose_right, near: float = 0.25, fov=90.0) -> np.ndarray:
    """Metres for every pixel of `left` (NaN = unknown). Poses are (position, forward, up) as measured by
    the arm; the second camera stood further to the right and looked (nearly) the same way: what is left
    of a turn between them is taken out first, half a degree would already spoil it."""
    f = left.shape[1] / 2 / np.tan(np.radians(fov) / 2)
    axes = [np.stack([np.cross(q[1], q[2]), -np.asarray(q[2]), q[1]]) for q in (pose_left, pose_right)]
    moved = axes[0] @ (np.asarray(pose_right[0]) - pose_left[0])
    baseline = float(moved[0])
    if baseline < 0.02 or abs(moved[1]) > 0.02 * max(1, baseline / 0.1):
        return np.full(left.shape[:2], np.nan, np.float32)
    K = np.array([[f, 0, left.shape[1] / 2], [0, f, left.shape[0] / 2], [0, 0, 1.0]])
    turn = K @ axes[0] @ axes[1].T @ np.linalg.inv(K)
    right = cv2.warpPerspective(np.ascontiguousarray(right), turn, right.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    a, b = (cv2.cvtColor(np.ascontiguousarray(p), cv2.COLOR_RGB2GRAY) for p in (left, right))
    if LEVEL:
        b = level(a, b, f, baseline)
    count = int(np.ceil(f * baseline / near / 16)) * 16
    count = min(count, 16 * (a.shape[1] // 32))
    size = 7
    m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=count, blockSize=size, P1=8 * size ** 2,
                              P2=40 * size ** 2, disp12MaxDiff=1, uniquenessRatio=12, speckleWindowSize=120,
                              speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    # (padding: otherwise a strip as wide as the largest disparity stays blind)
    pad = ((0, 0), (count, 0))
    d = m.compute(np.pad(a, pad, "edge"), np.pad(b, pad, "edge"))[:, count:].astype(np.float32) / 16
    texture = cv2.boxFilter(np.abs(cv2.Sobel(a, cv2.CV_32F, 1, 0)), -1, (size, size))
    with np.errstate(divide="ignore"):
        return np.where((d > 1.0) & (texture > 12), f * baseline / d, np.nan)


LEVEL = True
PLAY = np.array([np.radians(0.4)] * 3 + [0.004] * 2)  # how much a cheap arm may be off: nod, roll, turn; up, forward (m)


def level(a, b, f, baseline, least=40):
    """Cheap servos have some play, so the second camera is turned a few tenths of a degree and moved a few
    millimetres from where the encoders say; a third of a degree to the side already makes everything 2 cm too near or
    far. The pictures themselves show it: were it all exact, every point would be at the SAME HEIGHT in both. How the
    heights differ over a wide picture -- everywhere alike, sloping, up in opposite corners, more for near things -- tells
    a nod from a roll, a turn and a shift. A small bundle adjustment: find all five, none further off than such an
    arm can be, and take the turning out of `b`. Returns `b`, unchanged if there is too little to go by."""
    sift = cv2.SIFT_create(2500, contrastThreshold=0.01)
    (ka, da), (kb, db) = sift.detectAndCompute(a, None), sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < least or len(kb) < least:
        return b
    two = [m for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2]
    good = [m for m, n in two if m.distance < 0.75 * n.distance]
    if len(good) < least:
        return b
    h, w = a.shape
    p = (np.array([ka[m.queryIdx].pt for m in good]) - (w / 2, h / 2)) / f
    q = (np.array([kb[m.trainIdx].pt for m in good]) - (w / 2, h / 2)) / f
    ok = (np.abs(q[:, 1] - p[:, 1]) < 0.03) & (p[:, 0] - q[:, 0] > -0.01) & (p[:, 0] - q[:, 0] < baseline / 0.2)
    p, q = p[ok], q[ok]
    if len(p) < least:
        return b
    x, y, up = q[:, 0], q[:, 1], q[:, 1] - p[:, 1]
    k, weight = np.zeros(5), np.ones(len(p))
    for _ in range(10):
        near = np.clip((p[:, 0] - x + (1 + x ** 2) * k[2]) / baseline, 0.1, 5)       # 1 / distance
        X = np.stack([1 + y ** 2, x, x * y, near, y * near], 1)
        sharp = 0.4 / f                               # how exactly a point can be found in a picture
        W = np.sqrt(weight)[:, None] / sharp
        k = np.linalg.lstsq(np.vstack([X * W, np.diag(1 / PLAY)]), np.concatenate([up * W[:, 0], np.zeros(5)]), rcond=None)[0]
        off = (up - X @ k) / sharp
        weight = 1 / (1 + (off / 2) ** 2) ** 2        # (wrong matches count for nothing)
    if (np.abs(off) < 2.5).sum() < least or (np.abs(k) > 3.5 * PLAY).any():
        return b
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    turn, _ = cv2.Rodrigues(np.array([k[0] + k[3] * np.median(near), -k[2], -k[1]]))
    return cv2.warpPerspective(b, K @ turn @ np.linalg.inv(K), (w, h), borderMode=cv2.BORDER_REPLICATE)


def passing(now, before, tolerance=3.0):
    """True distances at single points of a picture from where the SAME camera stood earlier (the robot walked in
    between): triangulation. `now`, `before` = (rgb, pos, fwd, up), square pictures of 90 degrees. Returns metres
    like `depth`, NaN nearly everywhere."""
    f = now[0].shape[1] / 2
    n = now[0].shape[1]
    out = np.full((n, n), np.nan, np.float32)
    sift = cv2.SIFT_create(3000, contrastThreshold=0.01)
    grey = [cv2.cvtColor(np.ascontiguousarray(v[0]), cv2.COLOR_RGB2GRAY) for v in (now, before)]
    (ka, da), (kb, db) = (sift.detectAndCompute(g, None) for g in grey)
    if da is None or db is None or len(kb) < 2:
        return out
    good = [m for m, o in (q for q in cv2.BFMatcher().knnMatch(da, db, k=2) if len(q) == 2) if m.distance < 0.75 * o.distance]
    if not good:
        return out
    p, q = np.array([ka[m.queryIdx].pt for m in good]), np.array([kb[m.trainIdx].pt for m in good])

    def rays(uv, v):
        right = np.cross(v[2], v[3])
        return v[2] + ((uv[:, :1] - n / 2) / f) * right - ((uv[:, 1:] - n / 2) / f) * np.asarray(v[3])
    a, b, step = rays(p, now), rays(q, before), np.asarray(before[1]) - now[1]
    # The point on ray a nearest to ray b, and how far it would then be off in the older picture.
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    z = (bb * (a @ step) - ab * (b @ step)) / np.maximum(aa * bb - ab ** 2, 1e-9)
    at = a * z[:, None] - step
    w = at @ np.asarray(before[2])
    u = n / 2 + f * (at @ np.cross(before[2], before[3])) / np.maximum(w, 1e-6)
    v = n / 2 - f * (at @ np.asarray(before[3])) / np.maximum(w, 1e-6)
    wide = np.sqrt(np.maximum(1 - ab ** 2 / (aa * bb), 0))            # the angle between both rays (its sine)
    ok = (z > 0.2) & (z < 4) & (w > 0.1) & (np.hypot(u - q[:, 0], v - q[:, 1]) < tolerance) & (wide > 0.04)
    for (x, y), d in zip(p[ok].astype(int), z[ok]):
        out[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = d
    return out


def fit(net, true, weight=None, rounds=6):
    """(a, b) so that 1 / (a / net + b) agrees with the `true` depths (arrays of the same length); outliers
    (edges, wrong matches) are weeded out. None if there is too little to go by."""
    ok = np.isfinite(true) & (true > 0.1) & (net > 0.05)
    x, y = 1 / net[ok], 1 / true[ok]
    if len(x) < 60 or np.ptp(np.percentile(x, (5, 95))) < 0.08:
        return None
    w = np.ones(len(x))
    for _ in range(rounds):
        X = np.stack([x, np.ones_like(x)], 1) * w[:, None]
        (a, b), *_ = np.linalg.lstsq(X, y * w, rcond=None)
        off = np.abs(a * x + b - y)
        w = 1 / np.maximum(off, 0.3 * np.median(off) + 1e-4) ** 0.5
        w[off > 4 * np.median(off) + 0.01] = 0
    return (float(a), float(b)) if a > 0 else None


def bend(net, ab) -> np.ndarray:
    return 1 / np.maximum(ab[0] / np.maximum(net, 0.05) + ab[1], 0.05)


def merge(net, true, reach=45.0):
    """The depth model's picture corrected region by region with the true (stereo) distances nearby: what
    is missing between textured spots gets its shape from the network and its distance from stereo.
    Returns (depth, trust 0..1); None if there is hardly any stereo to go by."""
    ok = np.isfinite(true)
    ab = fit(net.ravel()[::5], true.ravel()[::5])
    if ok.mean() < 0.01:
        return None
    base = bend(net, ab) if ab else net * float(np.median(true[ok] / np.maximum(net[ok], .05)))
    inv, want = 1 / base, np.where(ok, 1 / np.where(ok, true, 1), 0)
    ratio = np.where(ok, want * base, 0).astype(np.float32)
    w = (ok & (ratio > 0.5) & (ratio < 2.0)).astype(np.float32)
    total, weight = np.zeros_like(w), np.full_like(w, 1e-4)
    for size, share in ((reach / 4, 8.0), (reach, 1.0), (4 * reach, 0.05)):      # nearest evidence first
        total += share * cv2.GaussianBlur(w * ratio, (0, 0), size)
        weight += share * cv2.GaussianBlur(w, (0, 0), size)
    out = 1 / np.maximum(inv * (total + 1e-4) / weight, 0.05)
    out = np.where(w > 0, true, out)
    # Trust only where a good part of the immediate surroundings was really measured.
    return out.astype(np.float32), np.clip(cv2.GaussianBlur(w, (0, 0), 7) / 0.35, 0.0, 1.0)
