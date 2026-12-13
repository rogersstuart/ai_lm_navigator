"""Diagnostic composite frame: a 2x2 panel + multi-line status bar, so a debug video shows the
agent's PERCEPTION internals, not just the camera.

  [ camera + VLM boxes      | depth map            ]
  [ trust/surface mask      | top-down occupancy   ]
  status: FSM state | target_view (vis/cx/area/dist/conf/triangulated) | coverage/objects/surfaces/goal

Boxes: objects green (target magenta), reflective surfaces cyan. Mask panel: surface pixels red,
untrusted-depth pixels blue. Map: planned path cyan, goal ring, objects amber (target magenta),
agent red + green heading. Used by --video --debug (one composite per action).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def _colorize_depth(depth, vmax):
    d = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0)
    n = np.clip(d / max(vmax, 0.1), 0.0, 1.0)
    g = (255.0 * (1.0 - n)).astype(np.uint8)          # near = bright, far = dark
    return np.stack([g, g, g], axis=-1)


def _map_panel(grid, memory, target_type, goal, path, size):
    base = grid.to_image()
    n = grid.n
    mp = Image.fromarray(base).convert("RGB")
    draw = ImageDraw.Draw(mp)

    def px(xz):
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
    t = target_type.lower()
    for e in memory.objects:
        x, y = px(e["world_xz"])
        is_t = t in e["label"].lower() or e["label"].lower() in t
        col = (255, 0, 255) if is_t else (255, 200, 0)
        r = 3 if is_t else 1
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col)
    mp = mp.resize((size, size), Image.NEAREST)
    ImageDraw.Draw(mp).text((4, 4), "map", fill=(0, 255, 0))
    return mp


def _cam_panel(rgb, target_type, dets, surfaces, size):
    cam = Image.fromarray(np.asarray(rgb)).convert("RGB").resize((size, size))
    d = ImageDraw.Draw(cam)
    t = target_type.lower()
    for det in dets or []:
        box = getattr(det, "box", None)
        if not box:
            continue
        x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) * size for v in box)
        is_t = t in det.label.lower() or det.label.lower() in t
        col = (255, 0, 255) if is_t else (0, 255, 0)
        d.rectangle([x0, y0, x1, y1], outline=col)
        d.text((x0 + 1, y0 + 1), det.label[:12], fill=col)
    for s in surfaces or []:
        box = s.get("box")
        if not box:
            continue
        x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) * size for v in box)
        d.rectangle([x0, y0, x1, y1], outline=(0, 200, 255))
        d.text((x0 + 1, y0 + 1), str(s.get("kind", "surf"))[:10], fill=(0, 200, 255))
    return cam


def _mask_panel(rgb, frame, size):
    base = (np.asarray(rgb).astype(np.float32) * 0.4).astype(np.uint8)
    if frame is not None:
        conf = getattr(frame, "conf", None)
        surf = getattr(frame, "surface", None)
        if conf is not None:
            base[~np.asarray(conf, dtype=bool)] = (0, 80, 255)     # untrusted depth = blue
        if surf is not None:
            base[np.asarray(surf, dtype=bool)] = (255, 0, 0)       # reflective surface = red
    img = Image.fromarray(base).convert("RGB").resize((size, size))
    ImageDraw.Draw(img).text((4, 4), "surf=red untrust=blue", fill=(0, 255, 0))
    return img


def depth_panel(frame, grid, size):
    if frame is not None and getattr(frame, "depth", None) is not None:
        return Image.fromarray(_colorize_depth(frame.depth, grid.near_field * 1.5)).resize((size, size))
    return Image.new("RGB", (size, size), (30, 30, 30))


def compose(rgb, grid, memory, target_type, status="", goal=None, path=None,
            frame=None, dets=None, surfaces=None, size=320):
    cam = _cam_panel(rgb, target_type, dets, surfaces, size)
    dep = depth_panel(frame, grid, size)
    ImageDraw.Draw(dep).text((4, 4), "depth", fill=(0, 255, 0))
    msk = _mask_panel(rgb, frame, size)
    mp = _map_panel(grid, memory, target_type, goal, path, size)

    bar = 64
    comp = Image.new("RGB", (size * 2, size * 2 + bar), (15, 15, 15))
    comp.paste(cam, (0, 0)); comp.paste(dep, (size, 0))
    comp.paste(msk, (0, size)); comp.paste(mp, (size, size))

    tv = memory.target_view(target_type)
    lines = [str(status)[:110]]
    if tv:
        cx, area, vis, dist = tv
        tri = memory.trusted_position(target_type) is not None
        lines.append(f"{target_type}: vis={vis} cx={cx:.2f} "
                     f"area={('%.3f' % area) if area is not None else '-'} dist={dist:.2f} "
                     f"conf={memory.confidence(target_type)} tri={tri}")
    else:
        lines.append(f"{target_type}: not in memory")
    g = f"({goal[0]:.1f},{goal[1]:.1f})" if goal is not None else "-"
    lines.append(f"coverage={grid.coverage():.0%}  objects={len(memory.objects)}  "
                 f"surfaces={len(surfaces or [])}  goal={g}")
    d = ImageDraw.Draw(comp)
    for i, ln in enumerate(lines):
        d.text((6, size * 2 + 4 + i * 18), ln[:130], fill=(240, 240, 240))
    return np.asarray(comp)
