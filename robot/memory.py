"""Persistent object memory -- what the robot has recognized and where, so the LLM can reason
about and navigate back to things it saw earlier but isn't looking at now.

It is a small TRACKER, not a label dictionary: noisy (VLM) detections are matched to existing
objects by SPATIAL proximity (the same physical thing even if its label varies frame-to-frame),
positions are EMA-smoothed to kill jitter, and labels are decided by majority vote. This stops
the agent chasing a 'moving' landmark and stops one fragile label fragmenting into many objects.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def _triangulate(rays):
    """Least-squares intersection of 2D world rays (bearing-only landmark localization, VSLAM
    standard). `rays` = [(ox, oz, bearing_rad, weight)]. Returns (xz, rms_residual_m, parallax_deg)
    or None. Each ray contributes the projector P=I-nnᵀ onto its perpendicular; x* solves
    (Σ wP) x = Σ wP o, i.e. the point closest to all rays."""
    if len(rays) < 3:
        return None
    A = np.zeros((2, 2))
    bvec = np.zeros(2)
    bs = []
    for ox, oz, b, w in rays:
        n = np.array([math.sin(b), math.cos(b)])
        P = np.eye(2) - np.outer(n, n)
        A += w * P
        bvec += w * (P @ np.array([ox, oz]))
        bs.append(b)
    parallax = math.degrees(max(bs) - min(bs))           # bearing spread (rays ~co-directional)
    if np.linalg.cond(A) > 1e6:                           # near-parallel -> ill-conditioned
        return None
    x = np.linalg.solve(A, bvec)
    res = 0.0
    for ox, oz, b, w in rays:
        n = np.array([math.sin(b), math.cos(b)])
        perp = (np.eye(2) - np.outer(n, n)) @ (x - np.array([ox, oz]))
        res += float(perp @ perp)
    return (float(x[0]), float(x[1])), math.sqrt(res / len(rays)), parallax


def _compatible(a: str, b: str) -> bool:
    """Do two free-text labels plausibly name the same thing? (substring or a shared word)."""
    a, b = a.lower(), b.lower()
    if a in b or b in a:
        return True
    return bool(set(a.split()) & set(b.split()))


class ObjectMemory:
    def __init__(self, merge_radius: float = 0.5, alpha: float = 0.4) -> None:
        self.objects: list[dict] = []
        self.merge_radius = merge_radius        # detections within this of a known object merge
        self.alpha = alpha                      # EMA weight for smoothing a tracked position
        self.bearing_gate = 10.0                # deg: same-label + same-direction -> same object
        self.singleton_ttl = 3                  # prune a count-1 track unseen for > this many steps
        self.max_objects = 150                  # hard cap (drop lowest-value tracks beyond this)

    def update(self, detections, step: int, pose=None) -> None:
        for e in self.objects:
            e["visible"] = False                # cleared; re-set for those seen this step
        for d in detections:
            # Associate by LABEL + (world proximity OR bearing direction). Monocular depth scatters
            # world_xz wildly, so distance-only matching fragments one chair into hundreds of
            # tracks; same label in the same DIRECTION is the depth-robust "same object" test.
            best, best_d = None, 1e9
            for e in self.objects:
                if not _compatible(e["label"], d.label):
                    continue
                dd = math.hypot(e["world_xz"][0] - d.world_xz[0], e["world_xz"][1] - d.world_xz[1])
                if dd >= self.merge_radius and pose is not None and d.bearing_world is not None:
                    exp = math.degrees(math.atan2(e["world_xz"][0] - pose.x,
                                                  e["world_xz"][1] - pose.z))
                    if abs((exp - d.bearing_world + 180) % 360 - 180) <= self.bearing_gate:
                        dd = min(dd, 0.2)        # same label + same bearing -> treat as a match
                if dd < best_d:
                    best, best_d = e, dd
            if best is not None and best_d < self.merge_radius:
                obj = best
                a = self.alpha
                bx, bz = obj["world_xz"]
                if not obj.get("triangulated"):     # EMA-smooth provisional pos until triangulated
                    obj["world_xz"] = (bx * (1 - a) + d.world_xz[0] * a,
                                       bz * (1 - a) + d.world_xz[1] * a)
                obj["votes"][d.label] = obj["votes"].get(d.label, 0) + 1
                obj["label"] = max(obj["votes"], key=obj["votes"].get)
                obj.update(dist=d.distance, bearing=d.bearing_deg, last_seen=step,
                           visible=True, count=obj["count"] + 1,
                           image_cx=d.image_cx, image_area=d.image_area)
            else:
                obj = {"label": d.label, "votes": {d.label: 1},
                       "world_xz": d.world_xz, "dist": d.distance,
                       "bearing": d.bearing_deg, "last_seen": step,
                       "count": 1, "visible": True,
                       "image_cx": d.image_cx, "image_area": d.image_area,
                       "rays": deque(maxlen=12), "triangulated": False, "pos_residual": None}
                self.objects.append(obj)
            # Bearing-only triangulation: the world bearing is reliable even when depth lies on a
            # reflective scene, so accumulate (robot pose, bearing) rays and intersect them. Once
            # there is enough parallax with a tight residual, this OVERRIDES the noisy EMA position.
            if pose is not None and getattr(d, "bearing_world", None) is not None:
                obj.setdefault("rays", deque(maxlen=12))
                obj["rays"].append((pose.x, pose.z, math.radians(d.bearing_world),
                                    (d.image_area or 0.001) + 1e-3))
                tri = _triangulate(list(obj["rays"]))
                if tri is not None and tri[2] >= 10.0 and tri[1] < 0.2:   # parallax>=10deg, rms<0.2m
                    obj["world_xz"] = tri[0]
                    obj["triangulated"] = True
                    obj["pos_residual"] = tri[1]

        # Prune transient phantoms (seen once, not re-confirmed within singleton_ttl) and cap the
        # tracker size -- without this, noisy depth grows it to thousands of one-shot ghosts.
        self.objects = [e for e in self.objects
                        if e["count"] >= 2 or (step - e["last_seen"]) <= self.singleton_ttl]
        if len(self.objects) > self.max_objects:           # keep the most-corroborated/recent
            self.objects.sort(key=lambda e: (e.get("triangulated", False), e["count"], e["last_seen"]),
                              reverse=True)
            self.objects = self.objects[:self.max_objects]

    def _match(self, target_type: str):
        t = target_type.lower()
        cands = [e for e in self.objects if t in e["label"].lower() or e["label"].lower() in t]
        return max(cands, key=lambda e: e["count"]) if cands else None

    def find(self, target_type: str):
        e = self._match(target_type)
        return e["world_xz"] if e else None

    def trusted_position(self, target_type: str):
        """Triangulated (reflection-robust) position of the target, or None if not yet trustworthy.
        Use this for navigating to a coordinate; `find` may still be a noisy single-view guess."""
        e = self._match(target_type)
        return e["world_xz"] if (e and e.get("triangulated")) else None

    def target_view(self, target_type: str):
        """Image-space signal for IBVS: (image_cx, image_area, visible_now, dist), or None.
        Prefers a CURRENTLY-VISIBLE matching detection (servo on the live, most-prominent object
        seen THIS frame) over a stale tracked entry -- noisy monocular depth fragments one mug
        into many tracked objects, so the highest-count one is often not the one in view."""
        t = target_type.lower()
        matches = [e for e in self.objects
                   if t in e["label"].lower() or e["label"].lower() in t]
        if not matches:
            return None
        visible = [e for e in matches if e.get("visible")]
        e = (max(visible, key=lambda x: x.get("image_area") or 0.0) if visible
             else max(matches, key=lambda x: x["count"]))
        return e.get("image_cx", 0.5), e.get("image_area"), bool(e.get("visible")), e["dist"]

    def visible_target(self, target_type: str, reach_m: float = 1.5) -> bool:
        t = target_type.lower()
        return any(e.get("visible") and e["dist"] <= reach_m
                   and (t in e["label"].lower() or e["label"].lower() in t) for e in self.objects)

    def confidence(self, target_type: str) -> int:
        """How many times the target has been corroborated (0 if never seen)."""
        e = self._match(target_type)
        return e["count"] if e else 0

    def near_target(self, target_type: str, x: float, z: float,
                    reach_m: float = 1.5, min_count: int = 2) -> bool:
        """Is the robot within reach of a CORROBORATED tracked target? Uses the remembered
        position, so the target need not be in view at the instant of arrival (a real robot
        localizes it once, then approaches the spot)."""
        t = target_type.lower()
        for e in self.objects:
            if e["count"] >= min_count and (t in e["label"].lower() or e["label"].lower() in t) \
                    and math.hypot(e["world_xz"][0] - x, e["world_xz"][1] - z) <= reach_m:
                return True
        return False

    def forget(self, target_type: str) -> None:
        t = target_type.lower()
        self.objects = [e for e in self.objects
                        if not (t in e["label"].lower() or e["label"].lower() in t)]

    def summary(self, max_items: int = 12) -> str:
        if not self.objects:
            return "Known objects: none recognized yet."
        rows = []
        for e in sorted(self.objects, key=lambda x: x["dist"]):
            tag = "in view" if e.get("visible") else "seen earlier"
            loc = "" if e.get("triangulated") else ", pos uncertain"
            rows.append(f"{e['label']} ({tag}, ~{e['dist']:.1f} m, bearing {e['bearing']:+.0f} deg{loc})")
        return "Known objects: " + "; ".join(rows[:max_items])
