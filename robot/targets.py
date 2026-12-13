"""What counts as the target: everyday synonyms, so "mug" and "cup" are the same errand.

`SAME_AS` groups simulator object types a person would accept for each other; `ALSO_CALLED` adds
plain-English names for the model's benefit (they are the same type, just said differently).
"""

from __future__ import annotations

SAME_AS = [{"Mug", "Cup"}]
ALSO_CALLED = {
    "Fridge": ["refrigerator"], "CoffeeMachine": ["coffee maker"], "GarbageCan": ["trash can", "bin"],
    "CellPhone": ["mobile phone"], "Television": ["TV"], "Sofa": ["couch"], "Oven": ["stove"],
    "Pan": ["frying pan"], "Pot": ["cooking pot"], "HousePlant": ["potted plant"],
}


def accepted_types(target: str) -> set[str]:
    """Simulator object types that count as finding `target`."""
    return next((set(g) for g in SAME_AS if target in g), {target})


def describe(target: str) -> str:
    """The target as told to the model, e.g. 'Mug (a cup counts too)'."""
    names = sorted(t.lower() for t in accepted_types(target) - {target}) + ALSO_CALLED.get(target, [])
    return f"{target} (a {' or '.join(names)} counts too)" if names else target
