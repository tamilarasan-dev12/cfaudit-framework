"""Step 2: Configure audit controls."""
from __future__ import annotations

import streamlit as st

from cfaudit_framework.frontend.workflow.common import METRIC_OPTIONS, go_to_step, safe_threshold


def render_configure() -> None:
    st.subheader("Step 2 of 6 - Configure Audit")
    st.caption("Choose fairness metrics and analysis options.")
    st.markdown("<br>", unsafe_allow_html=True)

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

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.caption("Fairness Configuration")
            selected_metrics = st.multiselect(
                "Fairness Metric Selection",
                options=METRIC_OPTIONS,
                default=[m for m in default_metrics if m in METRIC_OPTIONS],
                key="wf_cfg_selected_metrics",
            )
            threshold = st.slider(
                "Threshold",
                min_value=0.0,
                max_value=1.0,
                value=safe_threshold(defaults.get("threshold"), default=0.5),
                step=0.01,
                key="wf_cfg_threshold",
            )

    with col_right:
        with st.container(border=True):
            st.caption("Advanced Analysis Toggles")
            enable_explainability = st.checkbox(
                "Enable Explainability",
                value=bool(defaults.get("enable_explainability", True)),
                key="wf_cfg_explainability",
            )
            enable_causal = st.checkbox(
                "Enable Causal Analysis",
                value=bool(defaults.get("enable_causal", True)),
                key="wf_cfg_causal",
            )
            enable_drift = st.checkbox(
                "Enable Drift Detection",
                value=bool(defaults.get("enable_drift", True)),
                key="wf_cfg_drift",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    can_run = bool(selected_metrics)
    if st.button("Run Audit 🚀", use_container_width=True, type="primary", disabled=not can_run):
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
