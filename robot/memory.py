"""Persistent object memory -- what the robot has recognized and where, so the LLM can reason
about and navigate back to things it saw earlier but isn't looking at now.

It is a small TRACKER, not a label dictionary: noisy (VLM) detections are matched to existing
objects by SPATIAL proximity (the same physical thing even if its label varies frame-to-frame),
positions are EMA-smoothed to kill jitter, and labels are decided by majority vote. This stops
the agent chasing a 'moving' landmark and stops one fragile label fragmenting into many objects.
"""

from __future__ import annotations

import math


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

    def update(self, detections, step: int) -> None:
        for e in self.objects:
            e["visible"] = False                # cleared; re-set for those seen this step
        for d in detections:
            best, best_d = None, 1e9
            for e in self.objects:
                dd = math.hypot(e["world_xz"][0] - d.world_xz[0], e["world_xz"][1] - d.world_xz[1])
                if dd < best_d:
                    best, best_d = e, dd
            # merge only if close AND label-compatible -- a tight-radius merge that ignored the
            # label absorbed mug detections into nearby clutter (a microwave/pan), losing the mug.
            if best is not None and best_d < self.merge_radius and _compatible(best["label"], d.label):
                a = self.alpha
                bx, bz = best["world_xz"]
                best["world_xz"] = (bx * (1 - a) + d.world_xz[0] * a,
                                    bz * (1 - a) + d.world_xz[1] * a)
                best["votes"][d.label] = best["votes"].get(d.label, 0) + 1
                best["label"] = max(best["votes"], key=best["votes"].get)
                best.update(dist=d.distance, bearing=d.bearing_deg, last_seen=step,
                            visible=True, count=best["count"] + 1,
                            image_cx=d.image_cx, image_area=d.image_area)
            else:
                self.objects.append({"label": d.label, "votes": {d.label: 1},
                                     "world_xz": d.world_xz, "dist": d.distance,
                                     "bearing": d.bearing_deg, "last_seen": step,
                                     "count": 1, "visible": True,
                                     "image_cx": d.image_cx, "image_area": d.image_area})

    def _match(self, target_type: str):
        t = target_type.lower()
        cands = [e for e in self.objects if t in e["label"].lower() or e["label"].lower() in t]
        return max(cands, key=lambda e: e["count"]) if cands else None

    def find(self, target_type: str):
        e = self._match(target_type)
        return e["world_xz"] if e else None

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
            rows.append(f"{e['label']} ({tag}, ~{e['dist']:.1f} m, bearing {e['bearing']:+.0f} deg)")
        return "Known objects: " + "; ".join(rows[:max_items])
