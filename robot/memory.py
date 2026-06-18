"""Persistent object memory -- what the robot has recognized and where, so the LLM can reason
about and navigate back to things it saw earlier but isn't looking at now. Updated each step
from the perception detections; nothing here uses privileged info beyond what detect() returns.
"""

from __future__ import annotations


class ObjectMemory:
    def __init__(self) -> None:
        self.objects: dict[str, dict] = {}      # key = lowercased label

    def update(self, detections, step: int) -> None:
        for e in self.objects.values():
            e["visible"] = False                # clear; re-set for those seen this step
        for d in detections:
            k = d.label.lower()
            e = self.objects.get(k, {"label": d.label, "count": 0})
            e.update(world_xz=d.world_xz, dist=d.distance, bearing=d.bearing_deg,
                     last_seen=step, visible=True, count=e.get("count", 0) + 1)
            self.objects[k] = e

    def find(self, target_type: str):
        """World (x,z) of a remembered object matching target_type (substring), or None."""
        t = target_type.lower()
        e = self.objects.get(t)
        if e is None:                            # fall back to a loose substring match
            e = next((v for k, v in self.objects.items() if t in k or k in t), None)
        return e["world_xz"] if e else None

    def visible_target(self, target_type: str, reach_m: float = 1.5) -> bool:
        t = target_type.lower()
        e = self.objects.get(t) or next(
            (v for k, v in self.objects.items() if t in k or k in t), None)
        return bool(e and e.get("visible") and e["dist"] <= reach_m)

    def summary(self, max_items: int = 12) -> str:
        if not self.objects:
            return "Known objects: none recognized yet."
        rows = []
        for e in sorted(self.objects.values(), key=lambda x: x["dist"]):
            tag = "in view" if e.get("visible") else "seen earlier"
            rows.append(f"{e['label']} ({tag}, ~{e['dist']:.1f} m, bearing {e['bearing']:+.0f} deg)")
        return "Known objects: " + "; ".join(rows[:max_items])
