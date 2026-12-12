"""Stage 2 eval: how far is neural monocular depth from AI2-THOR's ground truth?

Runs a scripted spin and, for each frame, compares NeuralDepth (Depth-Anything V2) against
ThorDepth (oracle): AbsRel, RMSE, and delta<1.25. Quantifies the sim-to-real depth error the
mapping stack must tolerate, since the Pi will only ever have the neural estimate.

    python eval/depth_eval.py --scene FloorPlan10 --frames 16

Setup: run_colab.ipynb cells 1-2 (the neural model also needs transformers/torch -- cell 1).
"""

from __future__ import annotations

import os
import sys

# This script lives in eval/, so put the repo root on the path for `import robot`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from robot.depth import NeuralDepth, ThorDepth
from robot.runner import build_controller, common_parser


def metrics(gt: np.ndarray, pred: np.ndarray, lo: float = 0.1, hi: float = 10.0):
    """Standard monocular-depth metrics over valid ground-truth pixels."""
    m = (gt > lo) & (gt < hi) & np.isfinite(pred) & (pred > 0)
    if m.sum() == 0:
        return None
    g, p = gt[m], pred[m]
    # Median scale-align pred to gt (monocular metric depth often has a global scale offset).
    scale = np.median(g) / np.median(p)
    ps = p * scale
    absrel = float(np.mean(np.abs(g - ps) / g))
    rmse = float(np.sqrt(np.mean((g - ps) ** 2)))
    d1 = float(np.mean(np.maximum(g / ps, ps / g) < 1.25))
    return absrel, rmse, d1, float(scale)


def main() -> None:
    ap = common_parser("Stage 2: neural vs ground-truth depth error.")
    ap.add_argument("--frames", type=int, default=16)
    args = ap.parse_args()

    c = build_controller(args.scene, args.width, args.height, depth=True, sim=args.sim)
    # scale=1.0 so we measure the RAW model output and report its true scale offset.
    oracle, neural = ThorDepth(), NeuralDepth(scale=1.0)

    acc = []
    for i in range(args.frames):
        c.step(action="RotateRight")
        e = c.last_event
        m = metrics(oracle.depth(e), neural.depth(e))
        if m:
            acc.append(m[:3])
            print(f"frame {i:2d} | AbsRel={m[0]:.3f} RMSE={m[1]:.3f} m  "
                  f"d<1.25={m[2]:.3f}  (scale x{m[3]:.2f})")
    if acc:
        a = np.array(acc).mean(0)
        print(f"[depth_eval] MEAN over {len(acc)} frames | AbsRel={a[0]:.3f} "
              f"RMSE={a[1]:.3f} m  d<1.25={a[2]:.3f}")
    c.stop()


if __name__ == "__main__":
    main()
