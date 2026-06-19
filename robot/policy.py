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

    def rank(self, target: str, seen_types) -> dict:
        """Rank which already-mapped landmark types the target is likely ON/NEAR, and suggest
        not-yet-seen types to explore toward. This is the LLM's real job -- a semantic-prior query
        called only a few times per episode (start + when new landmark types appear), NOT per step."""
        types = ", ".join(sorted(set(seen_types))) or "(none yet)"
        user = (f"A robot is searching a home for a {target}. It has mapped these object types: "
                f"{types}. Rank which of THOSE the {target} is most likely ON or NEAR (most likely "
                f"first). Also list up to 3 object types NOT in that list that, if found, would lead "
                f"to the {target}. Reply STRICT JSON: {{\"ranked\":[types...], \"explore\":"
                f"[types...], \"reasoning\":short}}.")
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system",
                           "content": "You rank likely locations of household objects."},
                          {"role": "user", "content": user}],
                response_format={"type": "json_object"})
            d = json.loads(resp.choices[0].message.content or "{}")
            return {"ranked": [str(x) for x in d.get("ranked", [])],
                    "explore": [str(x) for x in d.get("explore", [])],
                    "reasoning": str(d.get("reasoning", ""))[:200]}
        except Exception as e:
            return {"ranked": list(seen_types), "explore": [], "reasoning": f"LLM error ({e})"}
