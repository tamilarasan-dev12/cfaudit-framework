"""Step 5: Mitigation workflow."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cfaudit_framework.frontend.services.api_client import APIClient
from cfaudit_framework.frontend.workflow.common import (
    compute_bias_severity,
    go_to_step,
    safe_float,
    safe_threshold,
)


STRATEGY_DISPLAY_TO_API: dict[str, str] = {
    "Reweighting": "Reweight Dataset",
    "Threshold Adjustment": "Threshold Adjustment",
    "Equalized Odds": "Equalized Odds",
}


def _impact_summary(payload: dict[str, Any]) -> dict[str, float]:
    baseline = payload.get("baseline", {}) if isinstance(payload, dict) else {}
    mitigated = payload.get("mitigated", {}) if isinstance(payload, dict) else {}
    base_metrics = baseline.get("metrics", {}) if isinstance(baseline, dict) else {}
    mit_metrics = mitigated.get("metrics", {}) if isinstance(mitigated, dict) else {}

    base_bias = compute_bias_severity(base_metrics if isinstance(base_metrics, dict) else {})
    mit_bias = compute_bias_severity(mit_metrics if isinstance(mit_metrics, dict) else {})
    if base_bias > 0:
        fairness_improvement = ((base_bias - mit_bias) / float(base_bias)) * 100.0
    else:
        fairness_improvement = 0.0

    base_acc = base_metrics.get("accuracy")
    mit_acc = mit_metrics.get("accuracy")
    acc_impact = 0.0
    if isinstance(base_acc, (int, float)) and isinstance(mit_acc, (int, float)):
        acc_impact = (float(mit_acc) - float(base_acc)) * 100.0

    return {"fairness_improvement_pct": float(fairness_improvement), "accuracy_impact_pct": float(acc_impact)}


def _fmt_metric(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "--"


def _before_after_table(base_metrics: dict[str, Any], mit_metrics: dict[str, Any] | None) -> pd.DataFrame:
    metrics = [
        ("statistical_parity_difference", "SPD"),
        ("disparate_impact", "DI"),
        ("equal_opportunity_difference", "EOD"),
    ]
    rows: list[dict[str, str]] = []
    for key, label in metrics:
        rows.append(
            {
                "Metric": label,
                "Before": _fmt_metric(base_metrics.get(key)),
                "After": _fmt_metric((mit_metrics or {}).get(key)),
            }
        )
    return pd.DataFrame(rows)


def render_mitigation(client: APIClient) -> None:
    st.subheader("Step 5: Mitigation")
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28);'>", unsafe_allow_html=True)

    run_result = st.session_state.get("wf_run_result")
    if not isinstance(run_result, dict):
        st.warning("Run the audit first.")
        return

    default_strategy = "Reweighting"
    current_payload = st.session_state.get("wf_mitigation_payload")
    summary = st.session_state.get("wf_mitigation_summary") or {}
    fairness = run_result.get("fairness", {})
    base_metrics = fairness.get("metrics", {}) if isinstance(fairness, dict) else {}

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Bias Mitigation**")
            st.caption("Recommended Strategy")
            strategy = st.selectbox(
                "Strategy",
                options=list(STRATEGY_DISPLAY_TO_API.keys()),
                index=list(STRATEGY_DISPLAY_TO_API.keys()).index(default_strategy),
                key="wf_mitigation_strategy",
            )
            st.metric(
                "Fairness Improvement",
                f"{safe_float(summary.get('fairness_improvement_pct'), default=0.0):+.1f}%"
                if current_payload
                else "Pending",
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Performance Impact**")
            st.metric(
                "Accuracy Impact",
                f"{safe_float(summary.get('accuracy_impact_pct'), default=0.0):+.1f}%"
                if current_payload
                else "Pending",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Apply Mitigation", type="primary", use_container_width=True):
        csv_bytes = run_result.get("prepared_csv")
        if not isinstance(csv_bytes, (bytes, bytearray)):
            st.error("Prepared dataset not available.")
            return
        try:
            payload = client.apply_mitigation(
                csv_bytes=bytes(csv_bytes),
                filename=str(st.session_state.get("wf_dataset_name") or "dataset.csv"),
                strategy=str(STRATEGY_DISPLAY_TO_API.get(str(strategy), "Reweight Dataset")),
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
            st.success("Mitigation applied.")

    payload = st.session_state.get("wf_mitigation_payload")
    mit_metrics = None
    if isinstance(payload, dict):
        mitigated = payload.get("mitigated", {}) if isinstance(payload.get("mitigated"), dict) else {}
        mit_metrics = mitigated.get("metrics", {}) if isinstance(mitigated.get("metrics"), dict) else None

    st.markdown("### Before vs After Comparison")
    st.dataframe(
        _before_after_table(base_metrics if isinstance(base_metrics, dict) else {}, mit_metrics),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Continue to Report", type="primary", use_container_width=True):
        go_to_step(6)
