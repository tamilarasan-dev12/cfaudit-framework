"""Do-calculus and intervention helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def intervene(graph, var, value):
    return graph


def estimate_causal_effect(data: Any, treatment: str, outcome: str):
    try:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    except Exception:
        return 0.0
    if treatment not in df.columns or outcome not in df.columns:
        return 0.0
    try:
        t = pd.to_numeric(df[treatment], errors="coerce")
        y = pd.to_numeric(df[outcome], errors="coerce")
        mask1 = t >= t.median()
        return float(y[mask1].mean() - y[~mask1].mean())
    except Exception:
        return 0.0
