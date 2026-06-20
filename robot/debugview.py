"""Diagnostic composite frame for debugging: [ camera | top-down occupancy map ] + status bar.

The map panel overlays what the agent is actually reasoning about -- the planned path (cyan),
the current navigation goal (cyan ring), every remembered object (amber dots; the TARGET in
magenta), and the agent (red dot + green heading from OccupancyGrid.to_image). A bottom bar shows
the FSM state / step / coverage / target distance. Used by --video --debug to record a debug reel
instead of the raw egocentric feed.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def compose(rgb, grid, memory, target_type, status="", goal=None, path=None, size=480):
    base = grid.to_image()                       # (n,n,3) uint8, flipped so +z is up
    n = grid.n
    mp = Image.fromarray(base).convert("RGB")
    draw = ImageDraw.Draw(mp)

    def px(xz):                                  # world (x,z) -> pixel (col, row) in the flipped map
        gx, gz = grid.world_to_cell(xz[0], xz[1])
        return (int(gx), int(n - 1 - gz))

    if path and len(path) >= 2:
        try:
            draw.line([px(p) for p in path], fill=(0, 180, 255), width=1)
        except Exception:
            pass
    if goal is not None:
        x, y = px(goal)
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(0, 255, 255), width=1)
    for e in memory.objects:
        x, y = px(e["world_xz"])
        t = target_type.lower()
        is_t = t in e["label"].lower() or e["label"].lower() in t
        col = (255, 0, 255) if is_t else (255, 200, 0)
        r = 3 if is_t else 1
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col)

    mp = mp.resize((size, size), Image.NEAREST)
    cam = Image.fromarray(np.asarray(rgb)).convert("RGB").resize((size, size))
    comp = Image.new("RGB", (size * 2, size + 28), (15, 15, 15))
    comp.paste(cam, (0, 0))
    comp.paste(mp, (size, 0))
    ImageDraw.Draw(comp).text((6, size + 8), str(status)[:160], fill=(240, 240, 240))
    return np.asarray(comp)
