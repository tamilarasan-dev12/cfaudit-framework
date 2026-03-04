"""Step 3: Running screen and workflow execution."""
from __future__ import annotations

import time
from typing import Any

import streamlit as st

from cfaudit_framework.frontend.services.api_client import APIClient
from cfaudit_framework.frontend.workflow.common import (
    add_model_predictions,
    choose_group_values,
    compute_accuracy,
    compute_ai_risk_score,
    compute_bias_severity,
    compute_drift_status,
    detect_positive_label,
    go_to_step,
    risk_level_from_bias_severity,
    safe_threshold,
)


def _render_stage_lines(stages: list[str], done: int, active: int) -> str:
    lines: list[str] = []
    for idx, label in enumerate(stages):
        if idx < done:
            prefix = "✔"
        elif idx == active:
            prefix = "▶"
        else:
            prefix = "○"
        lines.append(f"{prefix} {label}")
    return "\n\n".join(lines)


def _execute_pipeline(client: APIClient) -> dict[str, Any]:
    cfg = st.session_state.get("wf_config") or {}
    if not cfg:
        raise RuntimeError("Missing audit configuration.")

    df = st.session_state.get("wf_dataset_df")
    if df is None:
        raise RuntimeError("Missing dataset.")
    model_bytes = st.session_state.get("wf_model_bytes")
    target_col = st.session_state.get("wf_target_col")
    protected_attrs = st.session_state.get("wf_protected_attrs") or []
    if not protected_attrs:
        raise RuntimeError("Select at least one protected attribute.")
    protected_col = str(protected_attrs[0])
    threshold = safe_threshold(cfg.get("threshold"), default=0.5)

    prepared_df, pred_col, prob_col, model_note = add_model_predictions(
        df,
        model_bytes=model_bytes,
        target_col=target_col,
        protected_attrs=protected_attrs,
        threshold=threshold,
    )
    if not pred_col and not prob_col:
        raise RuntimeError("Unable to resolve prediction source.")

    privileged_value, unprivileged_value = choose_group_values(prepared_df, protected_col=protected_col)
    positive_label = detect_positive_label(prepared_df[pred_col]) if pred_col else "1"
    prepared_csv = prepared_df.to_csv(index=False).encode("utf-8")

    fairness_payload = client.fairness_audit(
        csv_bytes=prepared_csv,
        filename=str(st.session_state.get("wf_dataset_name") or "dataset.csv"),
        protected_col=protected_col,
        privileged_value=privileged_value,
        unprivileged_value=unprivileged_value,
        label_col=target_col or None,
        pred_col=pred_col,
        prob_col=prob_col,
        positive_label=str(positive_label),
        threshold=threshold,
        n_bootstrap=0,
        ci_level=0.95,
    )

    deep_payload = None
    if bool(cfg.get("enable_explainability")) or bool(cfg.get("enable_causal")) or bool(cfg.get("enable_drift")):
        deep_payload = client.deep_analysis(
            csv_bytes=prepared_csv,
            filename=str(st.session_state.get("wf_dataset_name") or "dataset.csv"),
            protected_col=protected_col,
            outcome_col=target_col or None,
        )

    metrics = fairness_payload.get("metrics", {}) if isinstance(fairness_payload, dict) else {}
    accuracy = compute_accuracy(prepared_df, target_col=target_col, pred_col=pred_col)
    if accuracy is not None:
        metrics.setdefault("accuracy", accuracy)

    bias_severity = compute_bias_severity(metrics if isinstance(metrics, dict) else {})
    ai_risk_score = compute_ai_risk_score(bias_severity)
    risk_level = risk_level_from_bias_severity(bias_severity)
    drift_status = compute_drift_status(prepared_df, enabled=bool(cfg.get("enable_drift")))

    selected_metric_keys = cfg.get("selected_metrics") or []
    selected_metrics = {
        k: v for k, v in (metrics or {}).items() if not selected_metric_keys or str(k) in selected_metric_keys
    }

    return {
        "fairness": fairness_payload,
        "deep_analysis": deep_payload,
        "prepared_csv": prepared_csv,
        "prepared_n_rows": int(prepared_df.shape[0]),
        "protected_col": protected_col,
        "privileged_value": privileged_value,
        "unprivileged_value": unprivileged_value,
        "pred_col": pred_col,
        "prob_col": prob_col,
        "target_col": target_col,
        "positive_label": str(positive_label),
        "selected_metrics": selected_metrics,
        "model_note": model_note,
        "accuracy": accuracy,
        "bias_severity": bias_severity,
        "ai_risk_score": ai_risk_score,
        "risk_level": risk_level,
        "drift_status": drift_status,
    }


def render_run(client: APIClient) -> None:
    st.subheader("Step 3: Running Audit")
    st.caption("Running AI Audit")
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28);'>", unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.8, 1])
    with center:
        with st.container(border=True):
            st.markdown("### Running AI Audit")
            progress = st.progress(0)
            stage_box = st.empty()

            stages = [
                "Loading Model",
                "Evaluating Fairness",
                "Generating SHAP Values",
                "Performing Causal Analysis",
                "Computing Risk Score",
            ]

            run_state = str(st.session_state.get("wf_run_state", "idle"))
            if run_state in {"pending", "idle"}:
                with st.spinner("Running AI Audit..."):
                    st.session_state["wf_run_state"] = "running"
                    try:
                        for idx, _ in enumerate(stages):
                            stage_box.markdown(_render_stage_lines(stages, done=idx, active=idx))
                            progress.progress(int(((idx + 1) / len(stages)) * 100))
                            time.sleep(0.2)
                        result = _execute_pipeline(client)
                        st.session_state["wf_run_result"] = result
                        st.session_state["wf_run_state"] = "done"
                        st.session_state["wf_run_error"] = None
                    except Exception as exc:
                        st.session_state["wf_run_state"] = "error"
                        st.session_state["wf_run_error"] = str(exc)

            run_state = str(st.session_state.get("wf_run_state", "idle"))
            if run_state == "done":
                stage_box.markdown(_render_stage_lines(stages, done=len(stages), active=-1))
                progress.progress(100)
                st.success("Audit run completed.")
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Continue to Results", type="primary", use_container_width=True):
                    go_to_step(4)
            elif run_state == "error":
                stage_box.markdown(_render_stage_lines(stages, done=0, active=-1))
                progress.progress(0)
                st.error(str(st.session_state.get("wf_run_error") or "Audit run failed."))
                if st.button("Retry Run", type="primary", use_container_width=True):
                    st.session_state["wf_run_state"] = "pending"
                    st.session_state["wf_run_error"] = None
                    st.rerun()
