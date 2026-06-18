"""LLM semantic policy -- the robot's deliberation. It does NOT perceive or steer; it decides
WHERE to go from the object memory + map, and the lower-level stack (planner + follower) drives
there. Ports navigator.py's notes-scratchpad + strict-JSON design, raised to high-level actions.

Actions:
  goto <objectType>  -- drive to a recognized object (must be in memory).
  explore            -- drive to the nearest map frontier to discover new area.
  done               -- declare the target reached (guarded: rejected unless truly in view+close).
"""

from __future__ import annotations

import json
import os

ACTIONS = ("goto", "explore", "done")

SYSTEM_PROMPT = (
    "You are the deliberative brain of a robot searching a real house to FIND and APPROACH a "
    "TARGET object. You do not see images or steer directly. Each turn you get: the TARGET, your "
    "OBJECT MEMORY (objects your vision has recognized, with rough distance/bearing, marked 'in "
    "view' or 'seen earlier'), a MAP note (whether unexplored frontier remains), and your NOTES.\n\n"
    "Decide WHERE to go; a lower-level navigator drives there.\n"
    " - If the TARGET is in your object memory, output action 'goto' with target = that object's "
    "label, to drive to it.\n"
    " - If it is NOT yet known, use commonsense about where such a thing lives (a Mug is near a "
    "CoffeeMachine/CounterTop/Sink; a Pillow on a Sofa/Bed): 'goto' a recognized landmark object "
    "likely near the target, or 'explore' to uncover new area.\n"
    " - Output 'done' ONLY when the TARGET is 'in view' AND within about 1.5 m. Never guess 'done'.\n\n"
    "Reply STRICT JSON: {\"reasoning\": short, \"action\": goto|explore|done, \"target\": the "
    "object label for goto (else \"\"), \"notes\": memory to carry forward (where you've looked, "
    "your plan)}."
)


class LLMPolicy:
    def __init__(self, model: str | None = None, client=None) -> None:
        from openai import OpenAI
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self.client = client or OpenAI()
        self.notes = ""

    def decide(self, target: str, memory_summary: str, map_note: str, feedback: str = "") -> dict:
        notes = self.notes.strip() or "(empty -- you just started)"
        user = (f"TARGET: a {target}.\n{memory_summary}\nMAP: {map_note}\n"
                f"{('NOTE: ' + feedback) if feedback else ''}\n"
                f"NOTES (your memory; update and return):\n{notes}\n\nReply STRICT JSON.")
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user}],
                response_format={"type": "json_object"})
            data = json.loads(resp.choices[0].message.content or "{}")
            action = data.get("action", "explore")
            if action not in ACTIONS:
                action = "explore"
            self.notes = str(data.get("notes", ""))[:2000]
            return {"action": action, "target": str(data.get("target", "")),
                    "reasoning": str(data.get("reasoning", ""))[:200]}
        except Exception as e:                   # network / parse -> safe default: explore
            return {"action": "explore", "target": "", "reasoning": f"LLM error ({e}); exploring."}
