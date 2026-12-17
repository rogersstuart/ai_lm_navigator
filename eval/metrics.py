"""Stage 4 metrics: Success Rate + SPL over a batch of (scene, target) object-goal episodes.

Runs the full agent (agent.run_episode) across scenes x targets on a SINGLE reused controller and
reports overall SR/SPL plus a per-target breakdown -- turning "it reached the mug once" into a
real, reportable result. Add --localize (--vo) to include odometry drift. --brain ranker runs the older pipeline for comparison.

    python eval/metrics.py --scenes FloorPlan10,FloorPlan1 --targets Mug,Apple,Bread \
        --localize --max-steps 40

SR = fraction of episodes where the SIMULATOR confirms the target is visible within 1.5 m (the
robot merely claiming it is counted separately as a false claim). SPL = success weighted by path
efficiency (shortest_path / max(shortest_path, path_travelled)). Setup: run_colab.ipynb cells 1-2;
key set. WARNING: every decision is an OpenAI vision call -- start small.
"""

from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.runner import (add_brain_arg, add_goal_arg, add_depth_arg, add_localize_arg, add_objects_arg, build_controller,
                          common_parser)
from agent import run_episode
from robot.targets import accepted_types


def main() -> None:
    ap = common_parser("Stage 4 metrics: SR + SPL over scenes x targets.")
    ap.add_argument("--model", default=None, help="override OPENAI_MODEL")
    ap.add_argument("--scenes", default="FloorPlan10", help="comma-separated iTHOR scenes")
    ap.add_argument("--targets", default="Mug,Apple,Bread", help="comma-separated objectTypes")
    add_brain_arg(ap)
    add_goal_arg(ap)
    add_depth_arg(ap)
    add_objects_arg(ap)
    add_localize_arg(ap)
    args = ap.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY first.")
    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    args.video = None                                   # no per-episode video in a batch

    c = build_controller(scenes[0], args.width, args.height, depth=args.depth == "thor",
                         sim=args.sim)
    rows, by_target = [], defaultdict(list)
    for scene in scenes:
        for target in targets:
            c.reset(scene)
            types = {o["objectType"] for o in c.last_event.metadata["objects"]}
            if not accepted_types(target) & types:
                print(f"{scene:14s} {target:12s} | (absent, skipped)")
                continue
            args.scene, args.target = scene, target
            from robot.brain import VisionBrain
            used = dict(VisionBrain.used)
            t0 = time.time()
            try:
                res, _ = run_episode(c, args)
            except Exception as e:                      # one bad episode shouldn't kill the batch
                print(f"{scene:14s} {target:12s} | ERROR {e!r}")
                continue
            res.update({k: VisionBrain.used[k] - used[k] for k in used}, seconds=time.time() - t0)
            rows.append(res)
            by_target[target].append(res)
            print(f"{scene:14s} {target:12s} | success={int(res['success'])} "
                  f"claimed={int(res['claimed'])} ({res['reason']}) "
                  f"steps={res['steps']:2d} spl={res['spl']:.2f} "
                  f"path={res['path_len']:.1f}m short={res['shortest']} "
                  f"gpt={res['calls']} tokens in={res['in']} out={res['out']} {res['seconds']:.0f}s", flush=True)
    c.stop()

    def agg(rs):
        n = len(rs)
        sr = sum(r["success"] for r in rs) / n if n else 0.0
        spl = sum(r["spl"] for r in rs) / n if n else 0.0
        return n, sr, spl

    print("\n=== per target ===")
    for t in targets:
        n, sr, spl = agg(by_target[t])
        if n:
            print(f"{t:12s} n={n:2d}  SR={sr:.2f}  SPL={spl:.2f}")
    n, sr, spl = agg(rows)
    false_claims = sum(r["claimed"] and not r["success"] for r in rows)
    print(f"\n=== OVERALL ({args.brain})  n={n}  SR={sr:.2f}  "
          f"SPL={spl:.2f}  false claims={false_claims}  GPT questions={sum(r['calls'] for r in rows)}  tokens "
          f"in={sum(r['in'] for r in rows)} out={sum(r['out'] for r in rows)} ===")


if __name__ == "__main__":
    main()
