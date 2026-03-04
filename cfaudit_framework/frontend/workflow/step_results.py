"""Step 4: Results dashboard."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cfaudit_framework.frontend.workflow.common import (
    RISK_COLORS,
    build_group_status_table,
    build_tradeoff_table,
    go_to_step,
    humanize_metric_name,
    metric_status,
    safe_float,
)


def _risk_badge(level: str) -> str:
    color = RISK_COLORS.get(level.upper(), RISK_COLORS["INFO"])
    return (
        f"<span style='padding:0.2rem 0.6rem;border-radius:999px;border:1px solid {color};"
        f"color:{color};font-weight:700;'>{level}</span>"
    )


def _render_executive_summary(result: dict[str, Any]) -> None:
    risk_score = safe_float(result.get("ai_risk_score"), default=0.0)
    risk_level = str(result.get("risk_level", "INFO")).upper()
    accuracy = result.get("accuracy")
    bias_severity = int(result.get("bias_severity", 0))
    drift_status = str(result.get("drift_status", "NOT ENABLED")).upper()

    st.subheader("Executive Summary")
    with st.container(border=True):
        st.markdown(
            (
                "<div style='font-size:2rem;font-weight:800;'>"
                f"AI Risk Score: {risk_score:.1f} / 10</div>"
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            (
                "<div style='font-size:1.1rem;font-weight:700;margin-top:0.15rem;'>"
                f"Risk Level: {risk_level}"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.markdown(_risk_badge(risk_level), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Accuracy", f"{float(accuracy):.1%}" if isinstance(accuracy, (int, float)) else "N/A")
        with c2:
            st.metric("Bias Severity", f"{bias_severity}/100")
        with c3:
            st.metric("Drift Status", drift_status)


def _render_bias_overview(result: dict[str, Any]) -> None:
    st.subheader("Bias Overview by Protected Attribute")
    fairness = result.get("fairness") or {}
    group_summary = fairness.get("group_summary", {}) if isinstance(fairness, dict) else {}

    summary_rows: list[dict[str, Any]] = []
    for group, values in group_summary.items():
        if isinstance(values, dict):
            rate = values.get("selection_rate")
            if isinstance(rate, (int, float)):
                summary_rows.append({"Group": str(group), "Positive Outcome Rate": float(rate)})

    with st.container(border=True):
        if summary_rows:
            chart_df = pd.DataFrame(summary_rows).sort_values("Positive Outcome Rate", ascending=False)
            st.bar_chart(chart_df.set_index("Group")["Positive Outcome Rate"], use_container_width=True)
        else:
            st.info("No group-level selection rates were returned.")

        status_df = build_group_status_table(group_summary if isinstance(group_summary, dict) else {})
        st.markdown("<br>", unsafe_allow_html=True)
        st.caption("Traffic Light Table")
        if status_df.empty:
            st.info("Group status is unavailable.")
        else:
            st.dataframe(status_df, use_container_width=True, hide_index=True)


def _render_expanders(result: dict[str, Any]) -> None:
    st.subheader("Expandable Analysis")
    fairness = result.get("fairness") or {}
    deep = result.get("deep_analysis") or {}
    metrics = result.get("selected_metrics") or fairness.get("metrics", {}) if isinstance(fairness, dict) else {}

    with st.expander("Detailed Fairness Metrics", expanded=False):
        if isinstance(metrics, dict) and metrics:
            rows: list[dict[str, str]] = []
            for name, value in metrics.items():
                status = metric_status(str(name), value)
                rows.append(
                    {
                        "Metric": humanize_metric_name(str(name)),
                        "Value": f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value),
                        "Status": status,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No fairness metrics available.")

    with st.expander("Explainability (SHAP)", expanded=False):
        explain = deep.get("explainability") if isinstance(deep, dict) else None
        features = explain.get("feature_importance") if isinstance(explain, dict) else None
        if isinstance(features, list) and features:
            exp_df = pd.DataFrame(features).head(12)
            if "importance" in exp_df.columns:
                exp_df["importance"] = pd.to_numeric(exp_df["importance"], errors="coerce").fillna(0.0)
                st.bar_chart(exp_df.set_index("feature")["importance"], use_container_width=True)
            st.dataframe(exp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Explainability output is not available for this run.")

    with st.expander("Causal Insights", expanded=False):
        causal = deep.get("causal_analysis") if isinstance(deep, dict) else None
        if isinstance(causal, dict) and causal:
            graph = causal.get("graph", {})
            edges = graph.get("edges", []) if isinstance(graph, dict) else []
            counterfactuals = causal.get("counterfactuals", [])
            effect_value = causal.get("estimated_effect")
            try:
                effect_txt = str(round(float(effect_value), 4))
            except Exception:
                effect_txt = "N/A"
            summary = pd.DataFrame(
                [
                    {"Field": "Treatment", "Value": str(causal.get("treatment", "N/A"))},
                    {"Field": "Outcome", "Value": str(causal.get("outcome", "N/A"))},
                    {"Field": "Estimated Effect", "Value": effect_txt},
                    {"Field": "Graph Edges", "Value": str(len(edges) if isinstance(edges, list) else 0)},
                    {"Field": "Counterfactuals", "Value": str(len(counterfactuals) if isinstance(counterfactuals, list) else 0)},
                ]
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)
        else:
            st.info("Causal output is not available for this run.")

    with st.expander("Data Distribution", expanded=False):
        distribution = deep.get("data_distribution") if isinstance(deep, dict) else None
        numeric_summary = distribution.get("numeric_summary") if isinstance(distribution, dict) else None
        if isinstance(numeric_summary, dict) and numeric_summary:
            dist_df = pd.DataFrame(numeric_summary).head(10)
            st.dataframe(dist_df, use_container_width=True)
        else:
            st.info("Distribution summary is not available.")


def _render_tradeoff(result: dict[str, Any]) -> None:
    st.subheader("Model Tradeoff")
    fairness = result.get("fairness") or {}
    base_metrics = fairness.get("metrics", {}) if isinstance(fairness, dict) else {}
    mitigation_payload = st.session_state.get("wf_mitigation_payload")
    mitigated_metrics = None
    if isinstance(mitigation_payload, dict):
        mitigated = mitigation_payload.get("mitigated", {})
        if isinstance(mitigated, dict):
            mitigated_metrics = mitigated.get("metrics", {})

    tradeoff_df = build_tradeoff_table(base_metrics if isinstance(base_metrics, dict) else {}, mitigated_metrics)
    with st.container(border=True):
        st.dataframe(tradeoff_df, use_container_width=True, hide_index=True)


def render_results() -> None:
    st.subheader("Step 4 of 6 - Results Dashboard")
    result = st.session_state.get("wf_run_result")
    if not isinstance(result, dict):
        st.warning("Run the audit first.")
        return

    _render_executive_summary(result)
    st.markdown("<br>", unsafe_allow_html=True)

    _render_bias_overview(result)
    st.markdown("<br>", unsafe_allow_html=True)

    _render_expanders(result)
    st.markdown("<br>", unsafe_allow_html=True)

    _render_tradeoff(result)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Continue to Mitigation", type="primary", use_container_width=True):
        go_to_step(5)
