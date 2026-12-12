"""Download iTHOR rooms for MuJoCo (Ai2's MolmoSpaces), fetching only what the rooms need.

    python tools/get_mujoco_scenes.py FloorPlan10 FloorPlan1      # named rooms
    python tools/get_mujoco_scenes.py kitchens                    # FloorPlan1..30

Rooms are ~5 MB each; the shared objects they use are fetched once (~0.5 GB). Files go to
~/.cache/ai_lm_navigator/molmospaces (override with NAV_SCENES).
"""

from __future__ import annotations

import io
import os
import re
import sys
import tarfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.mujoco_sim import scenes_dir

BASE = "https://huggingface.co/datasets/allenai/molmospaces/resolve/main/mujoco"
SCENES, OBJECTS = "scenes/ithor/20251217", "objects/thor/20251117"


def _get(url, start=None, size=None) -> bytes:
    req = urllib.request.Request(url)
    if start is not None:
        req.add_header("Range", f"bytes={start}-{start + size - 1}")
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if size is not None and len(data) != size:
        raise RuntimeError(f"{url}: expected {size} bytes, got {len(data)}")
    return data


def _index(key) -> dict:
    """{package name: row} -- where each package sits inside the big shard files."""
    import pyarrow.parquet as pq
    rows = pq.read_table(io.BytesIO(_get(f"{BASE}/{key}/pkgs-00000-of-00001.parquet"))).to_pylist()
    return {r["path"]: r for r in rows}


def _install(key, row, dest) -> None:
    import zstandard
    print(f"  {row['path']} ({row['size'] / 1e6:.0f} MB)", flush=True)
    data = _get(f"{BASE}/{key}/shards/{row['shard_id']:05d}.tar", row["offset"], row["size"])
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        tar.extractall(dest, filter="data")          # "data" refuses paths outside dest


def main() -> None:
    names = sys.argv[1:] or ["FloorPlan10"]
    if names == ["kitchens"]:
        names = [f"FloorPlan{i}" for i in range(1, 31)]
    root = scenes_dir()
    rooms, objects = root / "scenes" / "ithor", root / "objects" / "thor"
    index, have = None, set()
    for n in names:
        if not (rooms / f"{n}_physics.xml").exists():
            index = index or _index(SCENES)
            row = index.get(f"ithor_{n}_physics.tar.zst")
            if row is None:
                raise SystemExit(f"No room called {n}. Rooms: FloorPlan1-30 kitchens, 201-230 living "
                                 "rooms, 301-330 bedrooms, 401-430 bathrooms.")
            _install(SCENES, row, rooms)
        have |= set(re.findall(r'objects/thor/([^/"]+)/', (rooms / f"{n}_physics.xml").read_text()))
    missing = sorted(h for h in have if not (objects / h).is_dir())
    if missing:
        index = _index(OBJECTS)
        for h in missing:
            row = index.get(f"thor_{h}.tar.zst")
            if row is None:
                raise SystemExit(f"The asset set has no package for {h!r}")
            _install(OBJECTS, row, objects)
    print(f"{len(names)} room(s) ready in {root}")


if __name__ == "__main__":
    main()
