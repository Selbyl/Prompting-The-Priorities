"""Compatibility helpers for SSVC figure-generation scripts."""

from __future__ import annotations

import ssvc

_ACTION_LABELS = {
    "track": "Track",
    "track_star": "Track*",
    "track*": "Track*",
    "attend": "Attend",
    "act": "Act",
}


def normalize_ssvc_action(action: object) -> str:
    """Translate current SSVC action values to the paper's display labels."""
    value = str(action).strip()
    return _ACTION_LABELS.get(value.lower(), value)


def evaluate_ssvc_decision(e: object, a: object, ti: object, mw: object) -> str:
    """Evaluate a CISA SSVC decision using the current package API."""
    values = tuple(str(value).strip().lower() for value in (e, a, ti, mw))
    if "unknown" in values:
        return "unknown"
    if "error" in values:
        return "error"

    decision = ssvc.Decision(
        exploitation=values[0],
        automatable=values[1],
        technical_impact=values[2],
        mission_wellbeing_impact=values[3],
    )
    return normalize_ssvc_action(decision.evaluate().action.value)
