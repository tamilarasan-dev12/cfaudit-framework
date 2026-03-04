"""Step 4: Results dashboard."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cfaudit_framework.frontend.workflow.common import go_to_step, humanize_metric_name, metric_status, safe_float


def _bias_severity_label(score: int) -> str:
    if score >= 50:
        return "High"
    if score >= 20:
        return "Moderate"
    return "Low"


def _render_executive_summary(result: dict[str, Any]) -> None:
    risk_score = safe_float(result.get("ai_risk_score"), default=0.0)
    risk_level = str(result.get("risk_level", "INFO")).upper()
    accuracy = result.get("accuracy")
    bias_score = int(result.get("bias_severity", 0))
    bias_label = _bias_severity_label(bias_score)
    drift_status = str(result.get("drift_status", "NOT ENABLED")).title()

    st.subheader("Executive Summary")
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:1.95rem;font-weight:800;'>AI Risk Score: {risk_score:.1f} / 10 ({risk_level} RISK)</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Accuracy", f"{float(accuracy):.1%}" if isinstance(accuracy, (int, float)) else "N/A")
        with c2:
            st.metric("AI Risk Score", f"{risk_score:.1f}")
        with c3:
            st.metric("Bias Severity", bias_label)
        st.caption(f"Drift Status: {drift_status}")


def _render_bias_overview(result: dict[str, Any]) -> None:
    st.subheader("Bias Overview by Group")
    fairness = result.get("fairness") or {}
    group_summary = fairness.get("group_summary", {}) if isinstance(fairness, dict) else {}

    summary_rows: list[dict[str, Any]] = []
    for group, values in group_summary.items():
        if isinstance(values, dict):
            rate = values.get("selection_rate")
            if isinstance(rate, (int, float)):
                summary_rows.append({"Group": str(group), "Approval Rate": float(rate)})

    with st.container(border=True):
        if not summary_rows:
            st.info("Group-level approval-rate data is unavailable for this run.")
            return

        chart_df = pd.DataFrame(summary_rows).sort_values("Approval Rate", ascending=False)
        groups = chart_df["Group"].tolist()
        rates = (chart_df["Approval Rate"] * 100.0).tolist()

        try:
            import matplotlib.pyplot as plt  # lazy import

            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            ax.bar(groups, rates, color="#2563EB")
            ax.set_ylabel("Approval Rate (%)")
            ax.set_ylim(0, max(max(rates) + 10.0, 100.0))
            ax.set_title("Approval Rate by Group")
            for idx, value in enumerate(rates):
                ax.text(idx, value + 1.2, f"{value:.1f}%", ha="center", va="bottom")
            st.pyplot(fig, use_container_width=True)
        except Exception:
            st.bar_chart(chart_df.set_index("Group")["Approval Rate"], use_container_width=True)

        chart_df["Approval Rate"] = chart_df["Approval Rate"].map(lambda v: f"{float(v):.1%}")
        st.dataframe(chart_df, use_container_width=True, hide_index=True)


def _render_expanders(result: dict[str, Any]) -> None:
    fairness = result.get("fairness") or {}
    deep = result.get("deep_analysis") or {}
    selected_metrics = result.get("selected_metrics")
    if isinstance(selected_metrics, dict) and selected_metrics:
        metrics = selected_metrics
    elif isinstance(fairness, dict):
        metrics = fairness.get("metrics", {})
    else:
        metrics = {}

    with st.expander("Fairness Metrics", expanded=False):
        if isinstance(metrics, dict) and metrics:
            rows: list[dict[str, str]] = []
            for name, value in metrics.items():
                rows.append(
                    {
                        "Metric": humanize_metric_name(str(name)),
                        "Value": f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value),
                        "Status": metric_status(str(name), value),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No fairness metrics available.")

    with st.expander("Explainability (SHAP)", expanded=False):
        explain = deep.get("explainability") if isinstance(deep, dict) else None
        if isinstance(explain, dict) and explain:
            st.json(explain)
        else:
            st.info("SHAP output is not available for this run.")

    with st.expander("Causal Analysis", expanded=False):
        causal = deep.get("causal_analysis") if isinstance(deep, dict) else None
        if isinstance(causal, dict) and causal:
            st.json(causal)
        else:
            st.info("Causal output is not available for this run.")

    with st.expander("Data Distribution", expanded=False):
        distribution = deep.get("data_distribution") if isinstance(deep, dict) else None
        if isinstance(distribution, dict) and distribution:
            st.json(distribution)
        else:
            st.info("Distribution summary is not available.")


def render_results() -> None:
    st.subheader("Step 4: Results Dashboard")
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28);'>", unsafe_allow_html=True)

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

    if st.button("Continue to Mitigation", type="primary", use_container_width=True):
        go_to_step(5)
