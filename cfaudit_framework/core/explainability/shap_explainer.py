"""SHAP explainer wrapper placeholder."""
from __future__ import annotations

from typing import Any


def explain_with_shap(model: Any, X):
    try:
        import shap  # type: ignore
    except Exception as e:
        raise RuntimeError("SHAP is not installed. Add `shap` to requirements to enable this feature.") from e

    explainer = shap.Explainer(model, X)
    values = explainer(X)
    return {"shap_values": values.values.tolist()}
