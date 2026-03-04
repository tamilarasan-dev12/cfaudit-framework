"""Step 5: Mitigation workflow."""
from __future__ import annotations

from typing import Any

import streamlit as st

from cfaudit_framework.frontend.services.api_client import APIClient
from cfaudit_framework.frontend.workflow.common import (
    build_tradeoff_table,
    compute_bias_severity,
    go_to_step,
    safe_float,
    safe_threshold,
)


def _suggest_strategy(run_result: dict[str, Any]) -> str:
    if run_result.get("prob_col") and run_result.get("target_col"):
        return "Equalized Odds"
    if run_result.get("prob_col"):
        return "Threshold Adjustment"
    return "Reweight Dataset"


def _impact_summary(payload: dict[str, Any]) -> dict[str, float]:
    baseline = payload.get("baseline", {}) if isinstance(payload, dict) else {}
    mitigated = payload.get("mitigated", {}) if isinstance(payload, dict) else {}
    base_metrics = baseline.get("metrics", {}) if isinstance(baseline, dict) else {}
    mit_metrics = mitigated.get("metrics", {}) if isinstance(mitigated, dict) else {}

    base_bias = compute_bias_severity(base_metrics if isinstance(base_metrics, dict) else {})
    mit_bias = compute_bias_severity(mit_metrics if isinstance(mit_metrics, dict) else {})
    if base_bias > 0:
        bias_reduction = ((base_bias - mit_bias) / float(base_bias)) * 100.0
    else:
        bias_reduction = 0.0

    base_acc = base_metrics.get("accuracy")
    mit_acc = mit_metrics.get("accuracy")
    acc_impact = 0.0
    if isinstance(base_acc, (int, float)) and isinstance(mit_acc, (int, float)):
        acc_impact = (float(mit_acc) - float(base_acc)) * 100.0

    return {"bias_reduction_pct": float(bias_reduction), "accuracy_impact_pct": float(acc_impact)}


def render_mitigation(client: APIClient) -> None:
    st.subheader("Step 5 of 6 - Mitigation")
    run_result = st.session_state.get("wf_run_result")
    if not isinstance(run_result, dict):
        st.warning("Run the audit first.")
        return

    default_strategy = _suggest_strategy(run_result)
    current_payload = st.session_state.get("wf_mitigation_payload")
    summary = st.session_state.get("wf_mitigation_summary") or {}

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.caption("Suggested Mitigation Strategy")
            strategy = st.selectbox(
                "Strategy",
                options=["Reweight Dataset", "Threshold Adjustment", "Equalized Odds"],
                index=["Reweight Dataset", "Threshold Adjustment", "Equalized Odds"].index(default_strategy),
                key="wf_mitigation_strategy",
            )
            st.metric(
                "Bias Reduction Impact %",
                f"{safe_float(summary.get('bias_reduction_pct'), default=0.0):+.1f}%"
                if current_payload
                else "Pending",
            )

    with c2:
        with st.container(border=True):
            st.caption("Performance Impact")
            st.metric(
                "Accuracy Impact %",
                f"{safe_float(summary.get('accuracy_impact_pct'), default=0.0):+.1f}%"
                if current_payload
                else "Pending",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Apply Mitigation", type="primary", use_container_width=True):
        fairness = run_result.get("fairness", {})
        csv_bytes = run_result.get("prepared_csv")
        if not isinstance(csv_bytes, (bytes, bytearray)):
            st.error("Prepared dataset not available.")
            return
        try:
            payload = client.apply_mitigation(
                csv_bytes=bytes(csv_bytes),
                filename=str(st.session_state.get("wf_dataset_name") or "dataset.csv"),
                strategy=str(strategy),
                protected_col=str(run_result["protected_col"]),
                privileged_value=str(run_result["privileged_value"]),
                unprivileged_value=str(run_result["unprivileged_value"]),
                label_col=run_result.get("target_col"),
                pred_col=run_result.get("pred_col"),
                prob_col=run_result.get("prob_col"),
                positive_label=str(run_result.get("positive_label", "1")),
                threshold=safe_threshold((st.session_state.get("wf_config") or {}).get("threshold"), default=0.5),
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state["wf_mitigation_payload"] = payload
            st.session_state["wf_mitigation_summary"] = _impact_summary(payload)
            if isinstance(fairness, dict):
                st.success("Mitigation applied.")

    payload = st.session_state.get("wf_mitigation_payload")
    if isinstance(payload, dict):
        baseline = payload.get("baseline", {}) if isinstance(payload.get("baseline"), dict) else {}
        mitigated = payload.get("mitigated", {}) if isinstance(payload.get("mitigated"), dict) else {}
        base_metrics = baseline.get("metrics", {}) if isinstance(baseline.get("metrics"), dict) else {}
        mit_metrics = mitigated.get("metrics", {}) if isinstance(mitigated.get("metrics"), dict) else {}
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(
            build_tradeoff_table(base_metrics, mit_metrics),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Continue to Report", type="primary", use_container_width=True):
        go_to_step(6)
