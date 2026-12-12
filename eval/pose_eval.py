"""Stage 3 eval: how far does EKF odometry drift from ground truth over a path?

Drives a scripted loop (forward runs + turns) and, each step, compares the EKF estimate to the
agent's true pose. Reports position and yaw error vs travelled distance -- the honest cost of
dead-reckoning a real robot with no global correction.

    python eval/pose_eval.py --scene FloorPlan10 --odom-noise 0.03

Setup: run_colab.ipynb cells 1-2.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from robot.estimator import EKF
from robot.localizer import Localizer
from robot.odometry import Odometry
from robot.runner import add_localize_arg, build_controller, common_parser


def main() -> None:
    ap = common_parser("Stage 3: EKF odometry drift vs ground truth.")
    add_localize_arg(ap)
    args = ap.parse_args()

    c = build_controller(args.scene, args.width, args.height, sim=args.sim)   # depth not needed here
    ag = c.last_event.metadata["agent"]
    x0, z0, y0 = ag["position"]["x"], ag["position"]["z"], ag["rotation"]["y"]
    loc = Localizer(Odometry(dist_noise=args.odom_noise, ang_noise=args.odom_noise),
                    EKF(x0, z0, y0))

    def sample():
        a = c.last_event.metadata["agent"]
        gx, gz, gy = a["position"]["x"], a["position"]["z"], a["rotation"]["y"]
        loc.observe(gx, gz, gy)
        ex, ez, ey = loc.pose()
        return math.hypot(ex - gx, ez - gz), abs((ey - gy + 180) % 360 - 180)

    plan = (["MoveAhead"] * 6 + ["RotateRight"] * 3) * 4        # a rough rectangular loop
    travelled = 0.0
    errs = [sample()]
    for i, action in enumerate(plan):
        c.step(action=action)
        if action == "MoveAhead" and c.last_event.metadata["lastActionSuccess"]:
            travelled += 0.25
        perr, yerr = sample()
        errs.append((perr, yerr))
        if i % 6 == 0:
            print(f"step {i:2d} | travelled {travelled:4.2f} m | pos err {perr:.3f} m | "
                  f"yaw err {yerr:.1f} deg")

    a = np.array(errs)
    print(f"[pose_eval] noise={args.odom_noise} | travelled {travelled:.2f} m | "
          f"final pos err {a[-1,0]:.3f} m, yaw err {a[-1,1]:.1f} deg | mean pos err "
          f"{a[:,0].mean():.3f} m over {len(a)} steps")
    c.stop()


if __name__ == "__main__":
    main()
