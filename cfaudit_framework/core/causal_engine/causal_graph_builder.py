"""Causal graph builder placeholder."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_causal_graph(data: Any, *, corr_threshold: float = 0.3):
    try:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    except Exception:
        return {"nodes": [], "edges": []}

    num = df.select_dtypes(include=["number"]).dropna(axis=1, how="all")
    if num.shape[1] < 2:
        return {"nodes": list(df.columns), "edges": []}

    corr = num.corr(numeric_only=True).fillna(0.0)
    nodes = list(df.columns)
    edges = []
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1 :]:
            w = float(corr.loc[a, b])
            if abs(w) >= float(corr_threshold):
                edges.append({"source": str(a), "target": str(b), "weight": w})
    return {"nodes": [str(n) for n in nodes], "edges": edges}
