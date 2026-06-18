"""LLM object-goal navigation in AI2-THOR (photorealistic interactive homes).

This ports the IP from the PyBullet project (ai_lm_simulator) to a simulator built for
embodied AI: the LLM is the deliberative policy, it reads a PLAIN-LANGUAGE description of
what it currently senses (built from AI2-THOR's semantic metadata -- cheap text, no per-step
image tokens), it carries a self-managed NOTES scratchpad as memory, and it emits high-level
actions. The task: FIND and APPROACH a target object in a real-looking house -- exactly the
setting where LLM navigation (commonsense about where things are, language reasoning) shines.

Runs on a GPU (Colab free tier via CloudRendering). The first cloud run is the integration
test: AI2-THOR API specifics may need small fixes from the logs.
"""

from __future__ import annotations

import argparse
import json
import math
import os

# --- high-level actions exposed to the LLM -> AI2-THOR controller calls ---------
# rotate step / move step are set on the Controller (rotateStepDegrees, gridSize).
ACTIONS = {
    "move_ahead": {"action": "MoveAhead"},
    "move_back": {"action": "MoveBack"},
    "turn_left": {"action": "RotateLeft"},
    "turn_right": {"action": "RotateRight"},
    "look_up": {"action": "LookUp"},
    "look_down": {"action": "LookDown"},
    "done": None,  # the LLM declares it has reached/approached the target
}


SYSTEM_PROMPT = (
    "You are an agent navigating a real house to FIND and APPROACH a TARGET object. You move "
    "in discrete steps and only ever SEE what is described to you in words (built from the "
    "robot's sensors) -- you never get raw images.\n\n"
    "Each turn you get: your heading, the TARGET, the objects currently IN VIEW (with rough "
    "direction -- ahead/left/right -- and distance), whether your last move was blocked, and "
    "your own NOTES from last step. Use commonsense about where objects live (a Mug is near "
    "a CoffeeMachine or counter; a Pillow is on a Sofa/Bed) to decide where to explore.\n\n"
    "Reach the target by getting it IN VIEW and CLOSE (within ~1.5 m). When it is clearly in "
    "view and close, output action 'done'.\n\n"
    "ACTIONS: move_ahead | move_back | turn_left | turn_right | look_up | look_down | done.\n"
    "Turning rotates a fixed step; move_ahead advances a fixed step. If a move was blocked, a "
    "wall/object is there -- turn and go around.\n\n"
    "Reply STRICT JSON: {\"reasoning\": short, \"action\": one of the actions, \"notes\": "
    "your updated memory to carry forward (where you've looked, your current plan)}. Keep "
    "reasoning brief; put durable memory in notes."
)


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _bearing_word(rel: float) -> str:
    a = abs(rel)
    if a < 20:
        return "ahead"
    if a > 150:
        return "behind you"
    side = "right" if rel > 0 else "left"
    if a < 70:
        return f"to your {side}"
    return f"far to your {side}"


def _dist_word(d: float) -> str:
    if d < 1.5:
        return "within reach"
    if d < 3.0:
        return "a few steps away"
    return "far"


def target_status(event, target_type: str, reach_m: float = 1.5):
    """Return (visible_and_close, nearest_distance_or_None) for the target object type."""
    best = None
    close = False
    for o in event.metadata["objects"]:
        if o["objectType"] != target_type:
            continue
        d = o["distance"]
        if best is None or d < best:
            best = d
        if o["visible"] and d <= reach_m:
            close = True
    return close, best


def format_observation(event, target_type: str, last_ok: bool) -> str:
    """Build the plain-language brief the LLM reads -- from AI2-THOR semantic metadata only."""
    ag = event.metadata["agent"]
    ax, az = ag["position"]["x"], ag["position"]["z"]
    yaw = ag["rotation"]["y"]

    lines = [f"TARGET: a {target_type}.",
             f"You are facing {yaw:.0f} deg.",
             "" if last_ok else "(Your last move was BLOCKED -- something is in the way.)"]

    seen = []
    target_line = None
    for o in event.metadata["objects"]:
        if not o["visible"]:
            continue
        dx = o["position"]["x"] - ax
        dz = o["position"]["z"] - az
        rel = _wrap_deg(math.degrees(math.atan2(dx, dz)) - yaw)
        desc = f"{o['objectType']} {_bearing_word(rel)}, {_dist_word(o['distance'])}"
        if o["objectType"] == target_type:
            target_line = f">>> TARGET {desc} <<<"
        else:
            seen.append((o["distance"], desc))
    if target_line:
        lines.append(target_line)
    if seen:
        seen.sort()
        lines.append("In view: " + "; ".join(d for _, d in seen[:10]))
    else:
        lines.append("In view: nothing notable -- explore (turn or move to a new area).")
    return "\n".join(l for l in lines if l != "")


# --- LLM policy (ports the notes-scratchpad design) -----------------------------

class LLMAgent:
    def __init__(self, model: str | None = None, client=None) -> None:
        from openai import OpenAI

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self.client = client or OpenAI()
        self.notes = ""

    def decide(self, obs_text: str) -> dict:
        notes = self.notes.strip() or "(empty -- you just started)"
        user = (f"NOTES (your memory from last step -- update and return):\n{notes}\n\n"
                f"=== WHAT YOU SENSE NOW ===\n{obs_text}\n\nReply STRICT JSON.")
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user}],
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            action = data.get("action", "turn_right")
            if action not in ACTIONS:
                action = "turn_right"
            self.notes = str(data.get("notes", ""))[:2000]
            return {"action": action, "reasoning": str(data.get("reasoning", ""))[:200]}
        except Exception as e:  # network / parse -> safe explore
            return {"action": "turn_right", "reasoning": f"LLM error ({e}); exploring."}


# --- episode --------------------------------------------------------------------

def run_episode(controller, target_type: str, agent: LLMAgent, max_steps: int = 60) -> dict:
    event = controller.step(action="Pass")  # initial observation
    last_ok = True
    for step in range(max_steps):
        close, dist = target_status(event, target_type)
        obs = format_observation(event, target_type, last_ok)
        decision = agent.decide(obs)
        act = decision["action"]
        dstr = f"{dist:.2f}m" if dist is not None else "unseen"
        print(f"step {step:2d} | target {dstr:7s} | {act:11s} | {decision['reasoning'][:60]}")

        if act == "done":
            ok = close
            print(f"  -> agent declared done. target close={ok}")
            return {"success": ok, "steps": step, "reason": "declared_done"}

        event = controller.step(**ACTIONS[act])
        last_ok = bool(event.metadata["lastActionSuccess"])

        # auto-success if the agent has genuinely reached the target
        close, _ = target_status(event, target_type)
        if close:
            print(f"  -> reached {target_type} (in view & within reach)")
            return {"success": True, "steps": step + 1, "reason": "reached"}

    return {"success": False, "steps": max_steps, "reason": "timeout"}


def build_controller(scene: str, width: int, height: int):
    from ai2thor.controller import Controller
    try:
        from ai2thor.platform import CloudRendering
        platform = CloudRendering          # headless GPU rendering (Colab)
    except Exception:
        platform = None                    # fall back to default (local display/GPU)
    kwargs = dict(agentMode="default", scene=scene, gridSize=0.25,
                  rotateStepDegrees=30, fieldOfView=90, width=width, height=height,
                  renderInstanceSegmentation=False)
    if platform is not None:
        kwargs["platform"] = platform
    return Controller(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM object-goal navigation in AI2-THOR.")
    ap.add_argument("--scene", default="FloorPlan10", help="iTHOR scene (kitchens: FloorPlan1-30)")
    ap.add_argument("--target", default="Mug", help="target objectType to find and approach")
    ap.add_argument("--model", default=None, help="override OPENAI_MODEL")
    ap.add_argument("--max-steps", type=int, default=60)
    # We navigate from semantic metadata, not pixels, so keep the render small -- this stays
    # fast even on CPU/llvmpipe rendering (Colab's free tier has no GPU graphics driver).
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--height", type=int, default=300)
    args = ap.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY first (e.g. os.environ['OPENAI_API_KEY']='sk-...').")

    print(f"[navigator] scene={args.scene} target={args.target}")
    controller = build_controller(args.scene, args.width, args.height)
    # sanity: is the target even in this scene?
    types = {o["objectType"] for o in controller.last_event.metadata["objects"]}
    if args.target not in types:
        print(f"[navigator] WARNING: '{args.target}' not in scene. Present: {sorted(types)[:20]}...")

    agent = LLMAgent(model=args.model)
    result = run_episode(controller, args.target, agent, max_steps=args.max_steps)
    print(f"[navigator] RESULT: {result}")
    controller.stop()


if __name__ == "__main__":
    main()
