"""Model loading utilities."""
from __future__ import annotations

from pathlib import Path

import joblib


def load_model(path: str):
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    return joblib.load(p)
