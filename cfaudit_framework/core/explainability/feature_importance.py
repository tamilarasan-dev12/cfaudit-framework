"""Feature importance helpers."""
from __future__ import annotations

from typing import Any

import numpy as np


def compute_feature_importance(model: Any, X):
    feature_names = None
    try:
        feature_names = list(getattr(X, "columns"))
        X_arr = X.to_numpy(dtype=float)
    except Exception:
        X_arr = np.asarray(X, dtype=float)

    if hasattr(model, "coef_"):
        coef = np.asarray(getattr(model, "coef_"), dtype=float)
        coef = coef.ravel()
        importances = np.abs(coef)
        if importances.size == 0:
            return {"importances": []}
        order = np.argsort(importances)[::-1]
        items = []
        for i in order[: min(20, importances.size)]:
            name = feature_names[int(i)] if feature_names and int(i) < len(feature_names) else f"f{i}"
            items.append({"feature": str(name), "importance": float(importances[int(i)])})
        return {"importances": items}

    return {"importances": []}
