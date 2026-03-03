"""LIME explainer wrapper placeholder."""
from __future__ import annotations

from typing import Any


def explain_with_lime(model: Any, instance):
    try:
        from lime.lime_tabular import LimeTabularExplainer  # type: ignore
    except Exception as e:
        raise RuntimeError("LIME is not installed. Add `lime` to requirements to enable this feature.") from e

    raise RuntimeError("LIME integration requires training data/context. Provide a fitted LimeTabularExplainer.")
