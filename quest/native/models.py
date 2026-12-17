"""Makes assets/models.bin and assets/controller_*.png for hands.h from the models of the WebXR Input Profiles (MIT license,
https://github.com/immersive-web/webxr-input-profiles). Only needed to make them anew:

    python models.py FOLDER        with meta-quest-touch-plus_left.glb, ..._right.glb, generic-hand_left.glb, ..._right.glb

models.bin, little endian, per hand (left, right): 6 parts of the controller (body, trigger, grip, stick, A or X, B or Y), each:
at rest and pressed (place, quaternion), middle (3), number of corners, per corner place, normal, picture (8 floats).
Then the hand: 25 inverse bind matrices (column by column; the OpenXR joints without the palm), number of corners, per corner
place, normal, 4 joints, 4 weights (14 floats)."""

import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOINTS = ["wrist"] + [f"thumb-{j}" for j in ("metacarpal", "phalanx-proximal", "phalanx-distal", "tip")] + \
    [f"{f}-finger-{j}" for f in ("index", "middle", "ring", "pinky")
     for j in ("metacarpal", "phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip")]


def load(path):
    b = path.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def numbers(j, data, i):
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    d = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
    c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    at, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or d.itemsize * c
    return np.stack([np.frombuffer(data, d, c, at + k * step) for k in range(a["count"])])


def turn(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def corners(j, data, prim, names):
    i = numbers(j, data, prim["indices"])[:, 0]
    return [numbers(j, data, prim["attributes"][n])[i].astype(np.float32) for n in names]


def main(folder):
    out = b""
    for side, low, high in (("left", "x", "y"), ("right", "a", "b")):
        j, data = load(folder / f"meta-quest-touch-plus_{side}.glb")
        node = {n.get("name"): n for n in j["nodes"]}

        def pose(name):
            n = node[name]
            return list(n.get("translation", (0, 0, 0))) + list(n.get("rotation", (0, 0, 0, 1)))
        for mesh, states in (("controller_mesh", None), ("trigger", "xr_standard_trigger_pressed"),
                             ("squeeze", "xr_standard_squeeze_pressed"), ("thumbstick", "xr_standard_thumbstick_pressed"),
                             (f"{low}_button", f"{low}_button_pressed"), (f"{high}_button", f"{high}_button_pressed")):
            n = node[mesh]
            p, normal, uv = corners(j, data, j["meshes"][n["mesh"]]["primitives"][0], ("POSITION", "NORMAL", "TEXCOORD_0"))
            R = turn(n.get("rotation", (0, 0, 0, 1)))
            p = p * n.get("scale", (1, 1, 1)) @ R.T + n.get("translation", (0, 0, 0))
            rest = pose(states + "_min") if states else [0, 0, 0, 0, 0, 0, 1]
            down = pose(states + "_max") if states else rest
            middle = (p.min(0) + p.max(0)) / 2 @ turn(rest[3:]).T + rest[:3]
            print(side, mesh, "middle", middle.round(4), len(p) // 3, "triangles")
            out += np.array([*rest, *down, *middle], "<f4").tobytes() + struct.pack("<i", len(p))
            out += np.hstack([p, normal @ R.T, uv]).astype("<f4").tobytes()
        pic = j["bufferViews"][j["images"][0]["bufferView"]]
        at = pic.get("byteOffset", 0)
        (HERE / "assets" / f"controller_{side}.png").write_bytes(data[at:at + pic["byteLength"]])

        j, data = load(folder / f"generic-hand_{side}.glb")
        skin = j["skins"][0]
        names = [j["nodes"][k]["name"] for k in skin["joints"]]
        inverse = numbers(j, data, skin["inverseBindMatrices"])
        prim = next(n for n in j["nodes"] if "mesh" in n)
        p, normal, which, weight = corners(j, data, j["meshes"][prim["mesh"]]["primitives"][0],
                                           ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"))
        which = np.array([JOINTS.index(n) for n in names])[which.astype(int)]
        out += np.stack([inverse[names.index(n)] for n in JOINTS]).astype("<f4").tobytes() + struct.pack("<i", len(p))
        out += np.hstack([p, normal, which, weight / weight.sum(1, keepdims=True)]).astype("<f4").tobytes()
    (HERE / "assets" / "models.bin").write_bytes(out)
    print(len(out), "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
