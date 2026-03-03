"""Display helpers for metrics, tables, and dataset profiling."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from frontend.components.theme import render_key_value_table


def _fmt_value(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)) and np.isfinite(float(value)):
        v = float(value)
        if abs(v) <= 1.0:
            return f"{v:.3f}"
        return f"{v:.2f}"
    return str(value)


def _humanize_metric(metric_key: str) -> str:
    return metric_key.replace("_", " ").strip().title()


def _metric_risk_class(metric_key: str, value: Any) -> str:
    if not isinstance(value, (int, float, np.floating)) or not np.isfinite(float(value)):
        return "neutral"
    numeric = float(value)
    key = metric_key.lower()
    if key in {"accuracy", "f1", "f1_score", "precision", "recall", "auc", "roc_auc"}:
        if numeric >= 0.9:
            return "good"
        if numeric >= 0.8:
            return "warn"
        return "risk"
    if key in {
        "statistical_parity_difference",
        "equal_opportunity_difference",
        "tpr_gap",
        "fpr_gap",
    }:
        abs_value = abs(numeric)
        if abs_value <= 0.1:
            return "good"
        if abs_value <= 0.2:
            return "warn"
        return "risk"
    if key in {"disparate_impact", "dir"}:
        if 0.8 <= numeric <= 1.25:
            return "good"
        if 0.7 <= numeric <= 1.43:
            return "warn"
        return "risk"
    if key in {"bias_severity_index", "bsi"}:
        if numeric <= 20:
            return "good"
        if numeric <= 50:
            return "warn"
        return "risk"
    return "neutral"


def _dominant_bsi(metrics: dict[str, Any]) -> tuple[str, Any] | None:
    keys = ["bias_severity_index", "bsi"]
    lowered = {k.lower(): k for k in metrics}
    for key in keys:
        if key in lowered:
            source_key = lowered[key]
            return source_key, metrics[source_key]
    return None


def show_metrics(metrics: dict[str, Any], *, columns: int = 4) -> None:
    """Render metric dictionaries as card-based displays."""
    if not metrics:
        st.info("No metrics available.")
        return

    dominant = _dominant_bsi(metrics)
    if dominant:
        key, value = dominant
        risk_class = _metric_risk_class(key, value)
        st.markdown(
            (
                f'<div class="cf-metric-dominant cf-metric-{risk_class}">'
                f'<div class="cf-metric-kicker">Bias Severity Index (BSI)</div>'
                f'<div class="cf-metric-dominant-value">{_fmt_value(value)} / 100</div>'
                '<div class="cf-metric-footnote">Composite fairness severity score</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )

    ordered = sorted(metrics.items(), key=lambda kv: kv[0].lower())
    filtered = [(k, v) for k, v in ordered if dominant is None or k != dominant[0]]
    if not filtered:
        return

    cols = st.columns(max(columns, 1))
    for idx, (key, value) in enumerate(filtered):
        risk_class = _metric_risk_class(key, value)
        with cols[idx % len(cols)]:
            st.markdown(
                (
                    f'<div class="cf-metric-card cf-metric-{risk_class}">'
                    f'<div class="cf-metric-key">{_humanize_metric(key)}</div>'
                    f'<div class="cf-metric-value">{_fmt_value(value)}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def dataset_profile(df: pd.DataFrame, *, label_col: str | None = None) -> None:
    """Render compact dataset diagnostics."""
    missing_cells = int(df.isna().sum().sum())
    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    missing_ratio = missing_cells / total_cells

    render_key_value_table(
        [
            ("Rows", f"{df.shape[0]:,}"),
            ("Columns", f"{df.shape[1]:,}"),
            ("Missing Cells", f"{missing_cells:,}"),
            ("Missing Ratio", f"{missing_ratio:.2%}"),
        ],
        left_header="Dataset Field",
        right_header="Observed Value",
    )

    with st.expander("Column Profile", expanded=False):
        profile = pd.DataFrame(
            {
                "column": df.columns,
                "dtype": [str(t) for t in df.dtypes],
                "missing": [int(df[c].isna().sum()) for c in df.columns],
                "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.dataframe(profile, use_container_width=True, hide_index=True)

    if label_col and label_col in df.columns:
        label_counts = (
            df[label_col]
            .astype(str)
            .value_counts(dropna=False)
            .rename_axis("label")
            .reset_index(name="count")
        )
        st.caption(f"Label Distribution: `{label_col}`")
        st.dataframe(label_counts, use_container_width=True, hide_index=True)


def metric_table(metrics: dict[str, Any], ci: dict[str, Any] | None = None) -> pd.DataFrame:
    """Create a metric table including confidence intervals when available."""
    rows: list[dict[str, Any]] = []
    ci = ci or {}
    for key, value in metrics.items():
        row = {"metric": key, "value": value}
        if key in ci and isinstance(ci[key], dict):
            row["ci_low"] = ci[key].get("low")
            row["ci_high"] = ci[key].get("high")
        rows.append(row)
    return pd.DataFrame(rows)
