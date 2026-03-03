"""Counterfactual analysis helpers."""
from __future__ import annotations

from typing import Any


def generate_counterfactuals(instance: dict[str, Any], model: Any | None = None, *, protected_key: str | None = None):
    if protected_key is None:
        return []
    if protected_key not in instance:
        return []

    val = instance[protected_key]
    if isinstance(val, str):
        if val.lower() in {"m", "male"}:
            flipped = "F"
        elif val.lower() in {"f", "female"}:
            flipped = "M"
        else:
            return []
    elif isinstance(val, (int, float)) and val in (0, 1):
        flipped = 1 - int(val)
    else:
        return []

    cf = dict(instance)
    cf[protected_key] = flipped
    return [cf]
