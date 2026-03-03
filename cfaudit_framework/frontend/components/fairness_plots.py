"""Fairness plotting helpers with Plotly-first visuals and graceful fallbacks."""
from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from frontend.components.theme import get_plotly_theme

try:
    import plotly.graph_objects as go

    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False


def _as_metric(metrics: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, (int, float, np.floating)) and np.isfinite(float(value)):
            return float(value)
    return default


def _risk_label(metric: str, value: float) -> str:
    key = metric.lower()
    if key == "disparate_impact":
        if 0.8 <= value <= 1.25:
            return "Low"
        if 0.7 <= value <= 1.43:
            return "Moderate"
        return "High"
    if key in {
        "statistical_parity_difference",
        "equal_opportunity_difference",
        "tpr_gap",
        "fpr_gap",
    }:
        abs_v = abs(value)
        if abs_v <= 0.1:
            return "Low"
        if abs_v <= 0.2:
            return "Moderate"
        return "High"
    return "Moderate"


def _prepare_metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, value in metrics.items():
        if isinstance(value, (int, float, np.floating)) and np.isfinite(float(value)):
            numeric = float(value)
            rows.append(
                {
                    "metric": key.replace("_", " ").title(),
                    "value": numeric,
                    "risk": _risk_label(key, numeric),
                }
            )
    return rows


def _altair_major_version() -> int:
    try:
        raw = str(getattr(alt, "__version__", "4"))
        return int(raw.split(".", maxsplit=1)[0])
    except Exception:
        return 4


def _selection_gap_by_tokens(group_summary: dict[str, dict[str, Any]], tokens: set[str]) -> float | None:
    rates: list[float] = []
    for group, values in group_summary.items():
        if not isinstance(values, dict):
            continue
        rate = values.get("selection_rate")
        if not isinstance(rate, (int, float, np.floating)) or not np.isfinite(float(rate)):
            continue
        group_key = str(group).lower()
        if any(token in group_key for token in tokens):
            rates.append(float(rate))
    if len(rates) < 2:
        return None
    return float(max(rates) - min(rates))


def _bias_category_scores(metrics: dict[str, Any], group_summary: dict[str, dict[str, Any]]) -> dict[str, float]:
    dpd = abs(_as_metric(metrics, "statistical_parity_difference", "demographic_parity_difference", default=0.15))
    eod = abs(_as_metric(metrics, "equal_opportunity_difference", "equalized_odds_gap", default=0.12))
    di = _as_metric(metrics, "disparate_impact", default=1.0)
    di_deviation = min(abs(1.0 - di), 1.0)
    base_score = max(0.0, min(1.0, 1.0 - (dpd * 0.52 + eod * 0.34 + di_deviation * 0.14)))

    gender_gap = _selection_gap_by_tokens(group_summary, {"male", "female", "man", "woman", "m", "f"})
    age_gap = _selection_gap_by_tokens(group_summary, {"young", "old", "adult", "senior", "junior", "age"})
    ethnicity_gap = _selection_gap_by_tokens(
        group_summary,
        {"asian", "black", "white", "hispanic", "latino", "ethnic", "race"},
    )

    def _score_from_gap(gap: float | None, fallback: float) -> float:
        if gap is None:
            return fallback
        return max(0.0, min(1.0, 1.0 - min(abs(gap), 1.0)))

    return {
        "Gender": _score_from_gap(gender_gap, base_score),
        "Age": _score_from_gap(age_gap, max(0.0, min(1.0, base_score - 0.05))),
        "Ethnicity": _score_from_gap(ethnicity_gap, max(0.0, min(1.0, base_score - 0.03))),
    }


def plot_bias_radar(metrics: dict[str, Any], group_summary: dict[str, dict[str, Any]] | None = None) -> None:
    """Render radar chart for fairness score across demographic categories."""
    summary = group_summary or {}
    scores = _bias_category_scores(metrics, summary if isinstance(summary, dict) else {})
    categories = list(scores.keys())
    values = [scores[c] for c in categories]
    categories_loop = categories + [categories[0]]
    values_loop = values + [values[0]]

    if _HAS_PLOTLY:
        theme = get_plotly_theme()
        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=values_loop,
                theta=categories_loop,
                fill="toself",
                name="Fairness Score",
                line={"color": theme["colorway"][0], "width": 3},
                fillcolor="rgba(59,130,246,0.28)",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=[0.8] * len(categories_loop),
                theta=categories_loop,
                name="Target Threshold",
                line={"color": theme["colorway"][2], "width": 2, "dash": "dash"},
            )
        )
        fig.update_layout(
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 24, "r": 24, "t": 20, "b": 20},
            polar={
                "bgcolor": theme["plot_bgcolor"],
                "radialaxis": {"range": [0, 1], "gridcolor": theme["grid_color"], "tickformat": ".0%"},
                "angularaxis": {"gridcolor": theme["grid_color"]},
            },
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "xanchor": "left", "x": 0},
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        return

    fallback = pd.DataFrame({"category": categories, "score": values})
    chart = (
        alt.Chart(fallback)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#3B82F6")
        .encode(x=alt.X("category:N", title=None), y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"))
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)


def plot_fairness_metrics(metrics: dict[str, Any]) -> None:
    """Render fairness metric values as color-coded bars."""
    rows = _prepare_metric_rows(metrics)
    if not rows:
        st.info("No fairness metrics to visualize.")
        return
    df = pd.DataFrame(rows)

    if _HAS_PLOTLY:
        theme = get_plotly_theme()
        risk_color = {"Low": "#10B981", "Moderate": "#F59E0B", "High": "#EF4444"}
        fig = go.Figure(
            data=[
                go.Bar(
                    x=df["metric"],
                    y=df["value"],
                    marker_color=[risk_color.get(str(item), theme["colorway"][0]) for item in df["risk"]],
                    customdata=np.stack([df["risk"]], axis=-1),
                    hovertemplate="%{x}<br>Value: %{y:.4f}<br>Risk: %{customdata[0]}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            plot_bgcolor=theme["plot_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 24, "r": 14, "t": 12, "b": 20},
            yaxis={"gridcolor": theme["grid_color"], "title": "Metric Value"},
            xaxis={"title": None},
            height=330,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        return

    color_scale = alt.Scale(domain=["Low", "Moderate", "High"], range=["#10B981", "#F59E0B", "#EF4444"])
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("metric:N", title=None, sort=None, axis=alt.Axis(labelAngle=-20, labelLimit=220)),
            y=alt.Y("value:Q", title="Metric Value"),
            color=alt.Color("risk:N", scale=color_scale),
            tooltip=["metric:N", alt.Tooltip("value:Q", format=".4f"), "risk:N"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)


def plot_disparity_ratio(disparate_impact: Any) -> None:
    """Render disparity impact gauge chart."""
    if not isinstance(disparate_impact, (int, float, np.floating)) or not np.isfinite(float(disparate_impact)):
        st.info("Disparity ratio is not available.")
        return

    ratio = float(disparate_impact)
    if _HAS_PLOTLY:
        theme = get_plotly_theme()
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=ratio,
                number={"valueformat": ".3f"},
                delta={"reference": 1.0, "valueformat": ".3f"},
                title={"text": "Disparate Impact Ratio"},
                gauge={
                    "axis": {"range": [0.0, 1.6], "tickwidth": 1},
                    "bar": {"color": theme["colorway"][0]},
                    "steps": [
                        {"range": [0.0, 0.8], "color": theme["gauge_steps"][0]},
                        {"range": [0.8, 1.25], "color": theme["gauge_steps"][2]},
                        {"range": [1.25, 1.6], "color": theme["gauge_steps"][1]},
                    ],
                    "threshold": {"line": {"color": "#111827", "width": 3}, "value": ratio},
                },
            )
        )
        fig.update_layout(
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 20, "r": 20, "t": 40, "b": 8},
            height=240,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        return

    gauge_segments = pd.DataFrame(
        [
            {"zone": "Critical", "start": 0.0, "end": 0.8, "color": "#EF4444"},
            {"zone": "Target", "start": 0.8, "end": 1.25, "color": "#10B981"},
            {"zone": "Watch", "start": 1.25, "end": 1.6, "color": "#F59E0B"},
        ]
    )
    marker_df = pd.DataFrame([{"ratio": max(0.0, min(ratio, 1.6))}])
    bars = (
        alt.Chart(gauge_segments)
        .mark_bar(size=28, cornerRadius=5)
        .encode(
            x=alt.X("start:Q", title="Disparity Ratio (DI)", scale=alt.Scale(domain=[0.0, 1.6])),
            x2="end:Q",
            color=alt.Color("zone:N", scale=alt.Scale(domain=gauge_segments["zone"], range=gauge_segments["color"])),
        )
    )
    marker = alt.Chart(marker_df).mark_rule(color="#111827", size=3).encode(x=alt.X("ratio:Q"))
    st.altair_chart((bars + marker).properties(height=90), use_container_width=True)


def plot_fairness_gauges(metrics: dict[str, Any]) -> None:
    """Render two KPI gauges for statistical parity and disparate impact."""
    spd = abs(_as_metric(metrics, "statistical_parity_difference", "demographic_parity_difference", default=0.0))
    di = _as_metric(metrics, "disparate_impact", default=1.0)
    parity_score = max(0.0, min(1.0, 1.0 - min(spd, 1.0)))

    if not _HAS_PLOTLY:
        st.metric("Statistical Parity Score", f"{parity_score:.3f}", delta=f"-{spd:.3f}")
        st.metric("Disparate Impact", f"{di:.3f}")
        return

    theme = get_plotly_theme()
    c1, c2 = st.columns(2)
    with c1:
        fig_parity = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=parity_score,
                number={"valueformat": ".2%"},
                title={"text": "Statistical Parity"},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": theme["colorway"][1]},
                    "steps": [
                        {"range": [0.0, 0.6], "color": theme["gauge_steps"][0]},
                        {"range": [0.6, 0.8], "color": theme["gauge_steps"][1]},
                        {"range": [0.8, 1.0], "color": theme["gauge_steps"][2]},
                    ],
                },
            )
        )
        fig_parity.update_layout(
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 20, "r": 20, "t": 40, "b": 10},
            height=250,
        )
        st.plotly_chart(fig_parity, use_container_width=True, config={"displayModeBar": False})

    with c2:
        fig_di = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=di,
                number={"valueformat": ".3f"},
                delta={"reference": 1.0, "valueformat": ".3f"},
                title={"text": "Disparate Impact"},
                gauge={
                    "axis": {"range": [0, 1.6]},
                    "bar": {"color": theme["colorway"][0]},
                    "steps": [
                        {"range": [0.0, 0.8], "color": theme["gauge_steps"][0]},
                        {"range": [0.8, 1.25], "color": theme["gauge_steps"][2]},
                        {"range": [1.25, 1.6], "color": theme["gauge_steps"][1]},
                    ],
                },
            )
        )
        fig_di.update_layout(
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 20, "r": 20, "t": 40, "b": 10},
            height=250,
        )
        st.plotly_chart(fig_di, use_container_width=True, config={"displayModeBar": False})


def plot_group_summary(group_summary: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Render group comparison bars and disparity line chart."""
    if not group_summary:
        st.info("No group summary returned.")
        return pd.DataFrame()

    gs_df = pd.DataFrame.from_dict(group_summary, orient="index").reset_index().rename(columns={"index": "group"})
    numeric_cols = [col for col in gs_df.columns if col != "group" and pd.api.types.is_numeric_dtype(gs_df[col])]
    if not numeric_cols:
        st.info("Group summary has no numeric values.")
        return gs_df

    comparison_cols = [col for col in ["selection_rate", "tpr", "fpr"] if col in numeric_cols]
    if not comparison_cols:
        comparison_cols = numeric_cols[: min(3, len(numeric_cols))]

    long_df = gs_df.melt(id_vars="group", value_vars=comparison_cols, var_name="metric", value_name="value")
    long_df["metric"] = long_df["metric"].str.replace("_", " ").str.title()

    if _altair_major_version() >= 5:
        group_bars = (
            alt.Chart(long_df)
            .mark_bar(size=26, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("metric:N", title=None),
                xOffset="group:N",
                y=alt.Y("value:Q", title="Rate", axis=alt.Axis(format=".0%", grid=True, gridColor="#DDE3EE")),
                color=alt.Color("group:N", title="Group"),
                tooltip=[
                    alt.Tooltip("group:N", title="Group"),
                    alt.Tooltip("metric:N", title="Metric"),
                    alt.Tooltip("value:Q", title="Value", format=".3f"),
                ],
            )
            .properties(height=320)
        )
    else:
        group_bars = (
            alt.Chart(long_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("group:N", title="Group"),
                y=alt.Y("value:Q", title="Rate", axis=alt.Axis(format=".0%", grid=True, gridColor="#DDE3EE")),
                color=alt.Color("group:N", title="Group"),
                column=alt.Column("metric:N", title=None),
                tooltip=[
                    alt.Tooltip("group:N", title="Group"),
                    alt.Tooltip("metric:N", title="Metric"),
                    alt.Tooltip("value:Q", title="Value", format=".3f"),
                ],
            )
            .properties(height=300)
        )
    st.altair_chart(group_bars, use_container_width=True)

    if "selection_rate" in gs_df.columns:
        rate_df = gs_df[["group", "selection_rate"]].copy().sort_values(by="selection_rate", ascending=True)
        disparity = float(rate_df["selection_rate"].max() - rate_df["selection_rate"].min())
        center = float(rate_df["selection_rate"].mean())
        disparity_line = (
            alt.Chart(rate_df)
            .mark_line(point=True, color="#3B82F6", strokeWidth=3)
            .encode(
                x=alt.X("group:N", title="Group"),
                y=alt.Y("selection_rate:Q", title="Approval Rate", axis=alt.Axis(format=".0%")),
                tooltip=[
                    alt.Tooltip("group:N", title="Group"),
                    alt.Tooltip("selection_rate:Q", title="Approval Rate", format=".3f"),
                ],
            )
        )
        center_rule = alt.Chart(pd.DataFrame({"center": [center]})).mark_rule(color="#F59E0B", strokeDash=[4, 4]).encode(y="center:Q")
        st.altair_chart((disparity_line + center_rule).properties(height=280), use_container_width=True)
        st.caption(f"Approval-rate disparity (max-min): {disparity:.3f}")

    return gs_df
