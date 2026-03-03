"""Reusable upload widgets."""
from __future__ import annotations

from typing import Tuple

import pandas as pd
import streamlit as st


def upload_csv_widget(
    *,
    label: str = "Upload dataset (CSV)",
    key: str | None = None,
) -> Tuple[pd.DataFrame | None, bytes | None, str | None]:
    """Upload and parse CSV with uniform error handling."""
    file = st.file_uploader(label, type=["csv"], key=key)
    if file is None:
        return None, None, None

    raw = file.getvalue()
    try:
        df = pd.read_csv(file)
    except Exception as e:
        st.error(f"Failed to parse CSV: {e}")
        return None, None, None
    return df, raw, file.name or "dataset.csv"
