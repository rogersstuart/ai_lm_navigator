"""Stage 4: the full object-goal navigation agent.

The honest stack end-to-end: camera -> depth (neural) -> occupancy map; camera -> object
perception (vision-LLM) -> object memory; EKF odometry for pose; and the LLM POLICY reasoning
over memory + map to issue high-level goto/explore, which the planner + follower actually drive.
This is the payoff: the LLM reasons its way to a target ("a mug lives by the coffee machine ->
goto there"), instead of v0's spin-in-place flailing.

    # fully honest config (RGB-only perception + odometry):
    python agent.py --scene FloorPlan10 --target Mug --depth neural --objects vlm \
        --localize --smooth --fps 24 --video run.mp4
    # fast oracle config to test the reasoning loop:
    python agent.py --scene FloorPlan10 --target Mug

Setup: run_colab.ipynb cells 1-2; OPENAI_API_KEY set.
"""

from __future__ import annotations

import math
import os

import numpy as np

from robot.controller import Follower
from robot.mapping import OccupancyGrid
from robot.memory import ObjectMemory
from robot.planner import Planner
from robot.policy import LLMPolicy
from robot.runner import (Recorder, add_depth_arg, add_localize_arg, add_objects_arg,
                          build_controller, common_parser, make_depth_source, make_localizer,
                          make_object_source, save_video)
from robot.sensors import ThorSensorSource


def _shortest_len(c, target, start):
    """Geodesic shortest-path length from `start` to the nearest `target` object (best-effort;
    falls back to straight-line if THOR's path query is unavailable)."""
    objs = [o for o in c.last_event.metadata["objects"] if o["objectType"] == target]
    if not objs:
        return None
    obj = min(objs, key=lambda o: o["distance"])
    try:
        e = c.step(action="GetShortestPathToObject", objectId=obj["objectId"])
        ar = e.metadata.get("actionReturn")
        corners = ar.get("corners") if isinstance(ar, dict) else ar
        if e.metadata.get("lastActionSuccess") and corners and len(corners) >= 2:
            return sum(math.dist((corners[i]["x"], corners[i]["z"]),
                                 (corners[i + 1]["x"], corners[i + 1]["z"]))
                       for i in range(len(corners) - 1))
    except Exception:
        pass
    op = obj["position"]
    return math.dist(start, (op["x"], op["z"]))


def run_episode(c, args):
    """Run one object-goal episode on controller `c` (reset to args.scene). Returns
    (result, recorder); result has success/steps/reason/path_len/shortest/spl. Does NOT stop
    the controller, so a metrics batch can reuse it across scenes."""
    c.reset(args.scene)
    sensor = ThorSensorSource(c, depth_source=make_depth_source(args.depth, args.depth_scale),
                              localizer=make_localizer(c, args.localize, args.odom_noise, args.vo))
    grid = OccupancyGrid()
    planner = Planner(grid)
    recorder = Recorder(smooth=args.smooth, substeps=args.substeps)
    follower = Follower(c, sensor, grid, planner, recorder=recorder)
    objects = make_object_source(args.objects)
    memory = ObjectMemory()
    policy = LLMPolicy(model=args.model)
    ag0 = c.last_event.metadata["agent"]["position"]
    start = (ag0["x"], ag0["z"])
    shortest = _shortest_len(c, args.target, start)

    def vlog(*a):
        if args.verbose:
            print("    .", *a)

    def perceive(step: int):
        f = sensor.read()
        grid.update(f)
        dets = objects.detect(f, args.target)                 # target-aware recognition
        memory.update(dets, step)
        if args.verbose:
            tv = memory.target_view(args.target)
            seen = ", ".join(sorted({d.label for d in dets})) or "-"
            t = (f"{args.target}: cx={tv[0]:.2f} "
                 f"area={('%.3f' % tv[1]) if tv[1] is not None else '-'} dist={tv[3]:.2f} "
                 f"vis={tv[2]} conf={memory.confidence(args.target)}") if tv \
                else f"{args.target}: not in memory"
            vlog(f"perceive: saw [{seen}] | {t}")
        return f

    def explore_step(step: int):
        """Guarantee the agent RELOCATES: turn toward the most open direction (from depth) and
        drive forward, mapping as it goes -- so search covers new ground instead of spinning in
        place (the failure the metrics exposed)."""
        d = sensor.read().depth
        h, w = d.shape
        band = d[h // 3: 2 * h // 3]
        clear = []
        for t in (band[:, :w // 3], band[:, w // 3: 2 * w // 3], band[:, 2 * w // 3:]):
            v = t[(t > 0.1) & (t < 8.0) & np.isfinite(t)]
            clear.append(float(np.median(v)) if v.size else 0.0)
        idx = int(np.argmax(clear))                   # 0=left, 1=centre, 2=right (most open)
        if idx == 0:
            recorder.step(c, "RotateLeft", degrees=40)
        elif idx == 2:
            recorder.step(c, "RotateRight", degrees=40)
        moved = 0
        for _ in range(4):
            e = recorder.step(c, "MoveAhead")
            grid.update(sensor.read())
            if not e.metadata["lastActionSuccess"]:
                recorder.step(c, "RotateRight", degrees=40)
                break
            moved += 1
        vlog(f"explore: open={['L', 'C', 'R'][idx]} moved {moved}")
        return perceive(step)

    def approach_target(step: int, budget: int = 40) -> bool:
        """IBVS final approach: servo on the target's IMAGE position (depth-INDEPENDENT) -- keep it
        centered horizontally and drive forward until it fills enough of the frame, looking down to
        catch objects on surfaces. No chasing a jittery depth-derived point. Traced (--verbose)."""
        AREA_OK, CX_TOL, HFOV = 0.012, 0.14, 90.0
        consec_miss, looked_down, acted, outcome = 0, False, 0, "budget"
        last = None                                       # (cx, area, dist) from last real sighting
        for _ in range(budget):
            perceive(step)
            v = memory.target_view(args.target)          # (image_cx, image_area, visible_now, dist)
            fresh = v is not None and v[2]
            if fresh:
                consec_miss = 0
                cx, area, _, dist = v
                last = (cx, area, dist)
            else:
                consec_miss += 1
                if last is None or consec_miss > 3:       # sustained loss -> re-acquire
                    if not looked_down:                   # objects sit on surfaces -> look down once
                        recorder.step(c, "LookDown"); looked_down = True
                        vlog("approach: lost -> look down")
                    elif consec_miss > 14:
                        outcome = "lost"; break
                    else:
                        recorder.step(c, "RotateRight", degrees=20)
                        vlog(f"approach: lost (miss {consec_miss}) -> search-rotate")
                    acted += 1
                    continue
                cx, area, dist = last                     # COAST on last-known through a brief flicker
            close = area >= AREA_OK if area is not None else dist <= 1.5
            tol = 0.30 if close else CX_TOL               # stop chasing centering once it fills frame
            tag = "fresh" if fresh else "coast"
            astr = f"{tag} cx={cx:.2f} area={('%.3f' % area) if area is not None else '-'} close={close}"
            if fresh and abs(cx - 0.5) <= tol and close:  # only declare reached on a FRESH detection
                outcome = "reached"; vlog(f"approach: {astr} -> REACHED"); break
            if abs(cx - 0.5) > tol:                       # center it: turn by the image offset
                td = (cx - 0.5) * HFOV
                recorder.step(c, "RotateRight" if td > 0 else "RotateLeft", degrees=min(abs(td), 20))
                vlog(f"approach: {astr} -> center {td:+.0f}deg")
            else:
                e = recorder.step(c, "MoveAhead")         # centered but not close -> drive in
                if not e.metadata["lastActionSuccess"]:
                    if fresh and ((area is not None and area >= AREA_OK * 0.5)
                                  or (area is None and dist <= 1.7)):
                        outcome = "reached"; vlog(f"approach: {astr} -> blocked+near REACHED"); break
                    recorder.step(c, "RotateRight", degrees=25)
                    vlog(f"approach: {astr} -> blocked, sidestep")
                else:
                    vlog(f"approach: {astr} -> advance")
            acted += 1
        if looked_down:
            recorder.step(c, "LookUp")
        print(f"[agent] approach {args.target}: {outcome} after {acted} actions")
        return outcome == "reached"

    f = perceive(0)
    recorder.capture(c)
    for _ in range(12):                           # initial 360 scan: see what's around spawn
        recorder.step(c, "RotateRight")
        f = perceive(0)
    print(f"[agent] scan done | {memory.summary()}")

    feedback = ""
    searched: list = []        # world positions already checked (episodic "I looked here")
    result = {"success": False, "steps": args.max_steps, "reason": "timeout"}

    for step in range(args.max_steps):
        # Trigger the approach on LIVE visibility, not the tracker's confidence: noisy monocular
        # depth fragments the mug into many 1-count objects, so count never accumulates -- but the
        # VLM detects the mug reliably nearly every frame. If it's in view, go to it (IBVS).
        tv = memory.target_view(args.target)
        if tv is not None and tv[2]:
            print(f"step {step:2d} | approach {args.target[:13]:13s} | in view, closing in")
            if approach_target(step):
                result = {"success": True, "steps": step, "reason": "reached"}
                print(f"  -> reached {args.target}"); break
            # Pursued a candidate but couldn't confirm it (false/edge detection) -> keep searching.
            feedback = (f"You approached a candidate {args.target} but couldn't confirm it; "
                        "search a different area.")
            f = perceive(step)
            continue

        cur = (f.pose.x, f.pose.z)
        # If we REMEMBER where the target is but it isn't in view, go to that spot and turn to
        # FACE it (fixes "target 0.8 m away but the agent never looks at it"). If we can't
        # re-acquire it there, the remembered position was stale -> drop it and search on.
        known = memory.find(args.target)
        if known is not None:
            if math.dist(cur, known) > follower.arrive_m + 0.3:
                follower.goto(known, max_actions=max(8, args.max_steps - step), log=False)
                f = perceive(step)
            # Local scan to RE-ACQUIRE line-of-sight to the remembered target (the seed scan saw
            # it from some angle, so a scan here will too) -- don't drop it after a single turn.
            acquired = False
            for _ in range(12):
                tv = memory.target_view(args.target)
                if tv is not None and tv[2]:
                    acquired = True
                    break
                recorder.step(c, "RotateRight", degrees=30)
                f = perceive(step)
            if acquired:
                print(f"step {step:2d} | reorient {args.target[:11]:11s} | re-acquired -> approach")
            else:
                memory.forget(args.target)
                print(f"step {step:2d} | reorient {args.target[:11]:11s} | can't re-acquire; dropping")
            continue

        # Not remembered -> LLM names a landmark to check; otherwise EXPLORE (physically relocate).
        frontier = grid.nearest_frontier(cur)
        note = "unexplored area remains." if frontier else "much of the area is explored."
        if searched:
            note += f" You have already searched {len(searched)} spot(s) without finding it."
        d = policy.decide(args.target, memory.summary(), note, feedback)
        feedback = ""
        print(f"step {step:2d} | {d['action']:7s} {d['target'][:13]:13s} | {d['reasoning'][:52]}")
        if d["action"] == "done":
            feedback = "You said done but the TARGET is not in view. Keep searching."
            continue

        landmark = memory.find(d["target"]) if d["action"] == "goto" else None
        if landmark is not None and not any(math.dist(landmark, s) < 1.5 for s in searched):
            res = follower.goto(landmark, max_actions=max(8, args.max_steps - step), log=False)
            searched.append(landmark)
            f = perceive(step)
            if res["status"] == "arrived" and res["actions"] == 0:
                f = explore_step(step)            # landmark already underfoot -> cover new ground
        else:
            f = explore_step(step)                # explore: guaranteed to relocate

    path_len = recorder.path_len
    if result["success"] and shortest:
        spl = shortest / max(shortest, path_len) if path_len > 0 else 1.0
    else:
        spl = 0.0
    result.update(path_len=round(path_len, 2),
                  shortest=round(shortest, 2) if shortest else None, spl=round(spl, 3))
    return result, recorder


def main() -> None:
    ap = common_parser("Stage 4: LLM object-goal navigation on the honest autonomy stack.")
    ap.add_argument("--model", default=None, help="override OPENAI_MODEL")
    add_depth_arg(ap)
    add_objects_arg(ap)
    add_localize_arg(ap)
    args = ap.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY first.")
    c = build_controller(args.scene, args.width, args.height, depth=True)
    result, recorder = run_episode(c, args)
    print(f"[agent] RESULT: {result}")
    c.stop()
    if args.video:
        save_video(recorder.frames, args.video, fps=args.fps)


if __name__ == "__main__":
    main()
