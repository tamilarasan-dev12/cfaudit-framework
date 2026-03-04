"""Step 2: Configure audit controls."""
from __future__ import annotations

import streamlit as st

from cfaudit_framework.frontend.workflow.common import go_to_step, safe_threshold


METRIC_LABEL_TO_KEY: dict[str, str] = {
    "SPD": "statistical_parity_difference",
    "DI": "disparate_impact",
    "EOD": "equal_opportunity_difference",
}


def render_configure() -> None:
    st.subheader("Step 2: Configure Audit")
    st.caption("Select fairness metrics, advanced analysis controls, and threshold settings.")
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28);'>", unsafe_allow_html=True)

    if st.session_state.get("wf_dataset_df") is None:
        st.warning("Upload assets first.")
        return

    defaults = st.session_state.get("wf_config") or {}
    default_metrics = defaults.get(
        "selected_metrics",
        [
            "statistical_parity_difference",
            "disparate_impact",
            "equal_opportunity_difference",
        ],
    )
    default_metric_labels = [label for label, key in METRIC_LABEL_TO_KEY.items() if key in default_metrics]

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("**Fairness Metrics**")
            selected_metric_labels = st.multiselect(
                "Select Metrics",
                options=list(METRIC_LABEL_TO_KEY.keys()),
                default=default_metric_labels or ["SPD", "DI", "EOD"],
                key="wf_cfg_selected_metric_labels",
            )
            st.caption("SPD: Statistical Parity Difference, DI: Disparate Impact, EOD: Equal Opportunity Difference")

    with col_right:
        with st.container(border=True):
            st.markdown("**Advanced Analysis**")
            enable_explainability = st.checkbox(
                "Explainability (SHAP)",
                value=bool(defaults.get("enable_explainability", True)),
                key="wf_cfg_explainability",
            )
            enable_causal = st.checkbox(
                "Causal Analysis",
                value=bool(defaults.get("enable_causal", True)),
                key="wf_cfg_causal",
            )
            enable_drift = st.checkbox(
                "Drift Detection",
                value=bool(defaults.get("enable_drift", True)),
                key="wf_cfg_drift",
            )

    with st.container(border=True):
        st.markdown("**Threshold Settings**")
        threshold = st.slider(
            "Fairness Threshold",
            min_value=0.0,
            max_value=1.0,
            value=safe_threshold(defaults.get("threshold"), default=0.8),
            step=0.01,
            key="wf_cfg_threshold",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    can_run = bool(selected_metric_labels)
    if st.button("Run Audit", use_container_width=True, type="primary", disabled=not can_run):
        selected_metrics = [METRIC_LABEL_TO_KEY[label] for label in selected_metric_labels]
        st.session_state["wf_config"] = {
            "selected_metrics": list(selected_metrics),
            "threshold": float(threshold),
            "enable_explainability": bool(enable_explainability),
            "enable_causal": bool(enable_causal),
            "enable_drift": bool(enable_drift),
        }
        st.session_state["wf_run_state"] = "pending"
        st.session_state["wf_run_error"] = None
        st.session_state["wf_run_result"] = None
        st.session_state["wf_mitigation_payload"] = None
        st.session_state["wf_mitigation_summary"] = None
        go_to_step(3)
