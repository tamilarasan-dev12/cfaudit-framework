"""Page: Fairness Dashboard."""
from __future__ import annotations

import json
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from frontend.components.data_preview import render_data_preview
from frontend.components.fairness_plots import (
    plot_bias_radar,
    plot_disparity_ratio,
    plot_fairness_gauges,
    plot_fairness_metrics,
    plot_group_summary,
)
from frontend.components.metrics_display import dataset_profile, metric_table, show_metrics
from frontend.components.report_generator import generate_pdf_report, generate_report
from frontend.components.theme import (
    apply_theme,
    auto_ping_backend,
    badge,
    log_event,
    render_badges,
    render_connection_badge,
    render_execution_log,
    render_quality_gates,
    render_key_value_table,
    render_sidebar,
    render_status_indicators,
    render_workflow_blueprint,
    section_card,
    section_header,
    set_module_progress,
    set_shell_context,
    stage_index_from_progress,
    workspace_header,
)
from frontend.components.upload_widget import upload_csv_widget
from frontend.services.api_client import APIClient


MODULE_CODE = "MOD-104"
MODULE_NAME = "Fairness Dashboard"


def _as_float(source: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in source and isinstance(source[key], (int, float)):
            return float(source[key])
    return default


def _compute_bsi(metrics: dict[str, Any], payload: dict[str, Any]) -> int:
    dpd = abs(_as_float(metrics, "statistical_parity_difference", "demographic_parity_difference"))
    eog = abs(_as_float(metrics, "equal_opportunity_difference", "equalized_odds_gap"))
    di = _as_float(metrics, "disparate_impact", default=1.0)

    raw_bias = _as_float(payload, "raw_dataset_bias", default=0.0)
    out_bias = _as_float(payload, "model_output_bias", default=0.0)
    amplification = abs(out_bias - raw_bias)

    di_penalty = 0.25 if di < 0.8 or di > 1.25 else 0.0
    score = (0.32 * dpd + 0.28 * eog + 0.2 * di_penalty + 0.2 * amplification) * 100.0
    return int(max(0, min(round(score), 100)))


def _risk_from_bsi(bsi: int) -> str:
    if bsi <= 20:
        return "Low"
    if bsi <= 50:
        return "Moderate"
    return "High"


def _risk_from_metric(metric: str, value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "warn"
    numeric = float(value)
    if metric == "disparate_impact":
        if 0.8 <= numeric <= 1.25:
            return "ok"
        if 0.7 <= numeric <= 1.43:
            return "warn"
        return "risk"
    if metric in {
        "statistical_parity_difference",
        "equal_opportunity_difference",
        "tpr_gap",
        "fpr_gap",
    }:
        abs_value = abs(numeric)
        if abs_value <= 0.1:
            return "ok"
        if abs_value <= 0.2:
            return "warn"
        return "risk"
    return "warn"


def _render_risk_badges(metrics: dict[str, Any]) -> None:
    if not metrics:
        return
    tokens: list[str] = []
    ordered_keys = [
        "statistical_parity_difference",
        "disparate_impact",
        "equal_opportunity_difference",
        "tpr_gap",
        "fpr_gap",
    ]
    for key in ordered_keys:
        if key in metrics:
            tokens.append(badge(f"{key}: {metrics[key]}", _risk_from_metric(key, metrics[key])))
    render_badges(tokens)


def _bias_type(metrics: dict[str, Any], bsi: int) -> str:
    di = _as_float(metrics, "disparate_impact", default=1.0)
    dpd = abs(_as_float(metrics, "statistical_parity_difference", "demographic_parity_difference"))
    eog = abs(_as_float(metrics, "equal_opportunity_difference", "equalized_odds_gap"))
    if di < 0.8 or di > 1.25:
        return "Outcome Allocation Bias"
    if dpd >= 0.2 and eog < 0.1:
        return "Representation Bias"
    if eog >= 0.2:
        return "Error-Rate Bias"
    if bsi > 40:
        return "Compound Bias"
    return "Mild Distribution Bias"


def _recommended_action(metrics: dict[str, Any], bsi: int) -> str:
    di = _as_float(metrics, "disparate_impact", default=1.0)
    eog = abs(_as_float(metrics, "equal_opportunity_difference", "equalized_odds_gap"))
    if bsi > 50:
        return "Re-train with debiased sampling and re-audit before deployment."
    if di < 0.8 or di > 1.25:
        return "Threshold adjustment with parity constraint tuning."
    if eog > 0.12:
        return "Apply post-processing equalized odds mitigation."
    return "Monitor fairness drift and re-audit weekly."


def _tradeoff_frame(fairness_constraint: float, baseline_accuracy: float, baseline_fairness: float) -> pd.DataFrame:
    fairness_axis = np.linspace(0.1, 1.0, 20)
    fairness_curve = np.clip(baseline_fairness + (fairness_axis - 0.55) * 0.45, 0.0, 1.0)
    accuracy_curve = np.clip(baseline_accuracy - (fairness_axis - 0.2) * 0.2, 0.55, 0.99)
    frame = pd.DataFrame(
        {
            "constraint": fairness_axis,
            "fairness_score": fairness_curve,
            "accuracy": accuracy_curve,
        }
    )
    current = frame.iloc[(frame["constraint"] - fairness_constraint).abs().argsort()[:1]].copy()
    current["current"] = "Current Setting"
    frame["current"] = "Trend"
    return pd.concat([frame, current], ignore_index=True)


def _tradeoff_chart(tradeoff_df: pd.DataFrame) -> alt.Chart:
    long = tradeoff_df.melt(
        id_vars=["constraint", "current"],
        value_vars=["accuracy", "fairness_score"],
        var_name="metric",
        value_name="value",
    )
    long["metric"] = long["metric"].map({"accuracy": "Accuracy", "fairness_score": "Fairness Score"})

    line = (
        alt.Chart(long[long["current"] == "Trend"])
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("constraint:Q", title="Fairness Constraint", axis=alt.Axis(format=".2f")),
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0.0, 1.0])),
            color=alt.Color("metric:N", scale=alt.Scale(domain=["Accuracy", "Fairness Score"], range=["#3B82F6", "#10B981"])),
            tooltip=[
                alt.Tooltip("constraint:Q", format=".2f", title="Constraint"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("value:Q", format=".3f", title="Score"),
            ],
        )
    )

    marker = (
        alt.Chart(long[long["current"] == "Current Setting"])
        .mark_point(size=150, filled=True, color="#EF4444")
        .encode(
            x="constraint:Q",
            y="value:Q",
            tooltip=[
                alt.Tooltip("constraint:Q", format=".2f", title="Current Constraint"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("value:Q", format=".3f", title="Score"),
            ],
        )
    )
    return (line + marker).properties(height=320)


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/04_fairness_dashboard.py", module_code=MODULE_CODE, module_name=MODULE_NAME)

    existing = st.session_state.get("fairness_result", {})
    existing_metrics = existing.get("metrics", {}) if isinstance(existing, dict) else {}
    existing_bsi = _compute_bsi(existing_metrics, existing) if existing_metrics else 35
    existing_risk = _risk_from_bsi(existing_bsi)
    compliance_status = "Compliant" if existing_risk == "Low" else "Under Review" if existing_risk == "Moderate" else "Re-Audit Required"
    set_module_progress(MODULE_CODE, 100 if existing_metrics else 18)

    set_shell_context(
        model_name=str(st.session_state.get("model_audit_model_name", "loan_v1.pkl")),
        risk_level=existing_risk,
        user_role="Admin",
        compliance_status=compliance_status,
        version="v2.0.0",
    )
    workspace_header(
        MODULE_CODE,
        "Fairness Audit Workspace",
        "Card-based diagnostics for group equity, bias severity scoring, and mitigation readiness.",
        risk_level=existing_risk,
    )

    progress_pct = int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0))
    blueprint_stage = stage_index_from_progress(progress_pct, 5)
    with section_card("Structured Workflow Blueprint", code="MOD-104.STR", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Data Intake", "Load and profile fairness evaluation dataset."),
                ("Protected Group Setup", "Define privileged and unprivileged slices."),
                ("Fairness Execution", "Run backend parity and impact metrics."),
                ("Mitigation Planning", "Choose corrective strategies and thresholds."),
                ("Compliance Export", "Generate executive + audit trail artifacts."),
            ],
            active_stage=blueprint_stage,
        )
        render_quality_gates(
            [
                ("Dataset Uploaded", bool(st.session_state.get("fairness_csv"))),
                ("Configuration Captured", bool(st.session_state.get("fairness_config"))),
                ("Audit Completed", bool(st.session_state.get("fairness_result"))),
                ("Mitigation Selected", bool(st.session_state.get("cf_mitigation_applied"))),
            ]
        )

    endpoint_key = f"{MODULE_CODE}_backend_url"
    api_key_key = f"{MODULE_CODE}_api_key"
    if endpoint_key not in st.session_state:
        st.session_state[endpoint_key] = "http://localhost:8000"
    if api_key_key not in st.session_state:
        st.session_state[api_key_key] = ""

    with st.sidebar:
        with st.expander("Connection Endpoint", expanded=False):
            st.text_input("Backend URL", key=endpoint_key)
            st.text_input("API Key (optional)", key=api_key_key, type="password")

    base_url = str(st.session_state.get(endpoint_key, "http://localhost:8000"))
    api_key = str(st.session_state.get(api_key_key, ""))
    client = APIClient(base_url=base_url, api_key=api_key or None)
    health_cache_key = f"{MODULE_CODE}_health_cache"
    health_status = auto_ping_backend(client, cache_key=health_cache_key, ttl_seconds=8.0)
    with st.sidebar:
        render_connection_badge(base_url=base_url, status=health_status)
        if st.button("Refresh Connection", use_container_width=True):
            st.session_state.pop(health_cache_key, None)
            health_status = auto_ping_backend(client, cache_key=health_cache_key, ttl_seconds=0.0)
            render_connection_badge(base_url=base_url, status=health_status)
        if st.button("Check Backend Health", use_container_width=True):
            health = client.health()
            st.write(health)
            level = "INFO" if "error" not in health else "WARN"
            st.session_state["mod104_health_checked"] = True
            log_event(MODULE_CODE, "Backend health check", level=level, detail=str(health))
        st.caption("Target fairness bounds: |SPD| <= 0.10, DI in [0.80, 1.25], |EOD| <= 0.10")

    with section_card("Dataset Intake", code="MOD-104.INP", icon="📥"):
        df, csv_bytes, csv_name = upload_csv_widget(label="Upload fairness dataset (CSV)", key="fairness_csv")

    if df is None or csv_bytes is None or csv_name is None:
        st.info("Upload a CSV dataset to begin fairness analysis.")
        section_header("Execution Log", code="MOD-104.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=10)
        return

    set_module_progress(MODULE_CODE, max(int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0)), 42))
    with section_card("Dataset Review", code="MOD-104.DAT", icon="🧾"):
        dataset_profile(df)
        render_data_preview(df, key_prefix="mod104_data_preview", preview_rows=1200)

    cols = list(df.columns)
    with section_card("Audit Configuration", code="MOD-104.CFG", icon="🎛"):
        protected_col = st.selectbox("Protected attribute column", options=cols)
        protected_values = sorted(df[protected_col].astype(str).dropna().unique().tolist())
        if len(protected_values) < 2:
            st.error("Protected attribute must include at least two distinct values.")
            section_header("Execution Log", code="MOD-104.LOG")
            render_execution_log(module_code=MODULE_CODE, limit=10)
            return

        cfg_c1, cfg_c2 = st.columns(2)
        with cfg_c1:
            privileged_value = st.selectbox("Privileged value", options=protected_values, index=0)
        with cfg_c2:
            unprivileged_value = st.selectbox(
                "Unprivileged value",
                options=protected_values,
                index=1 if len(protected_values) > 1 else 0,
            )

        label_col = st.selectbox("Label column (optional)", options=[""] + cols, index=0)
        pred_col = st.selectbox("Prediction column (optional)", options=[""] + cols, index=0)
        prob_col = st.selectbox("Probability column (optional)", options=[""] + cols, index=0)
        positive_label = st.text_input("Positive label", value="1")

        threshold = 0.5
        if prob_col:
            st.caption("Decision threshold for probability-based predictions")
            threshold = st.slider(
                "Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.01,
                help="Used when a probability column is provided.",
            )

        with st.expander("Confidence intervals (bootstrap)", expanded=False):
            n_bootstrap = st.number_input("Bootstrap samples (0 disables)", min_value=0, max_value=5000, value=0, step=50)
            ci_level = st.slider("CI level", min_value=0.5, max_value=0.99, value=0.95, step=0.01)

        if not pred_col and not prob_col:
            st.warning("Select at least one of Prediction column or Probability column.")

        set_module_progress(MODULE_CODE, max(int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0)), 68))
        run = st.button("Run Fairness Audit", type="primary", use_container_width=True)
        if run:
            log_event(
                MODULE_CODE,
                "Fairness audit started",
                level="INFO",
                detail=(
                    f"dataset={csv_name}, protected_col={protected_col}, "
                    f"privileged={privileged_value}, unprivileged={unprivileged_value}"
                ),
            )
            with st.spinner("Computing fairness metrics..."):
                try:
                    result = client.fairness_audit(
                        csv_bytes=csv_bytes,
                        filename=csv_name,
                        protected_col=protected_col,
                        privileged_value=str(privileged_value),
                        unprivileged_value=str(unprivileged_value),
                        label_col=label_col or None,
                        pred_col=pred_col or None,
                        prob_col=prob_col or None,
                        positive_label=positive_label,
                        threshold=float(threshold),
                        n_bootstrap=int(n_bootstrap),
                        ci_level=float(ci_level),
                    )
                except Exception as exc:
                    st.error(str(exc))
                    log_event(MODULE_CODE, "Fairness audit failed", level="RISK", detail=str(exc))
                else:
                    st.session_state["fairness_result"] = result
                    st.session_state["fairness_config"] = {
                        "protected_col": protected_col,
                        "privileged_value": privileged_value,
                        "unprivileged_value": unprivileged_value,
                    }
                    set_module_progress(MODULE_CODE, 100)
                    st.success("Audit completed. Review the sections below.")
                    log_event(MODULE_CODE, "Fairness audit completed", level="INFO", detail=f"rows={result.get('n_rows', 'n/a')}")

    result = st.session_state.get("fairness_result")
    if not result:
        with section_card("Audit Results", code="MOD-104.OUT", icon="📌"):
            st.info("Run an audit from the configuration card to view results.")
        section_header("Execution Log", code="MOD-104.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=12)
        return

    metrics = result.get("metrics", {})
    metrics_ci = result.get("metrics_ci", {})
    group_summary = result.get("group_summary", {})

    bsi = _compute_bsi(metrics, result)
    risk_level = _risk_from_bsi(bsi)
    bias_type = _bias_type(metrics, bsi)
    recommendation = _recommended_action(metrics, bsi)
    metrics_with_bsi = dict(metrics)
    metrics_with_bsi["bias_severity_index"] = bsi

    compliance_status = "Compliant" if risk_level == "Low" else "Under Review" if risk_level == "Moderate" else "Re-Audit Required"
    set_shell_context(risk_level=risk_level, compliance_status=compliance_status)

    with section_card("Executive Summary", code="MOD-104.EXE", icon="📄"):
        summary_rows = [
            ("Risk Level", risk_level),
            ("Bias Severity Index", f"{bsi}/100"),
            ("Bias Type", bias_type),
            ("Recommended Action", recommendation),
        ]
        render_key_value_table(summary_rows, left_header="Summary Field", right_header="Current Value")

        bias_detected = "Yes" if bsi > 20 else "No"
        re_audit = "Required" if risk_level == "High" else "Not Required"
        mitigation = "Applied" if st.session_state.get("cf_mitigation_applied", False) else "Pending"
        render_status_indicators(
            [
                ("✅", "Audit Complete"),
                ("⚠", f"Bias Detected: {bias_detected}"),
                ("🔄", f"Re-Audit: {re_audit}"),
                ("🧪", f"Mitigation: {mitigation}"),
            ]
        )

    perf_keys = {"accuracy", "f1", "f1_score", "precision", "recall", "auc", "roc_auc"}
    performance_metrics = {k: v for k, v in metrics_with_bsi.items() if k in perf_keys or k == "bias_severity_index"}
    fairness_keys = {
        "statistical_parity_difference",
        "demographic_parity_difference",
        "disparate_impact",
        "equal_opportunity_difference",
        "equalized_odds_gap",
        "tpr_gap",
        "fpr_gap",
        "bias_severity_index",
    }
    fairness_metrics = {k: v for k, v in metrics_with_bsi.items() if k in fairness_keys}

    if performance_metrics:
        with section_card("Model Performance", code="MOD-104.PERF", icon="📊"):
            show_metrics(performance_metrics)

    with section_card("Fairness Metrics", code="MOD-104.MET", icon="⚖"):
        _render_risk_badges(metrics)
        show_metrics(fairness_metrics or metrics_with_bsi)
        metrics_df = metric_table(metrics_with_bsi, metrics_ci)
        if not metrics_df.empty:
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    with section_card("Bias Diagnosis", code="MOD-104.BIAS", icon="🧠"):
        dpd = abs(_as_float(metrics, "statistical_parity_difference", "demographic_parity_difference"))
        eog = abs(_as_float(metrics, "equal_opportunity_difference", "equalized_odds_gap"))
        di = _as_float(metrics, "disparate_impact", default=1.0)
        render_key_value_table(
            [
                ("Primary Bias Type", bias_type),
                ("DPD Magnitude", f"{dpd:.3f}"),
                ("EOG Magnitude", f"{eog:.3f}"),
                ("Disparity Ratio (DI)", f"{di:.3f}"),
            ],
            left_header="Diagnostic Signal",
            right_header="Observed Value",
        )

    with section_card("Fairness Visual Diagnostics", code="MOD-104.VIZ", icon="📈"):
        viz_left, viz_right = st.columns(2)
        with viz_left:
            st.caption("Group comparison bars and disparity line")
            gs_df = plot_group_summary(group_summary if isinstance(group_summary, dict) else {})
        with viz_right:
            st.caption("Category fairness radar (Gender, Age, Ethnicity)")
            plot_bias_radar(metrics, group_summary if isinstance(group_summary, dict) else {})

        st.caption("Animated gauge indicators")
        plot_fairness_gauges(metrics)
        st.caption("Disparity ratio gauge")
        plot_disparity_ratio(metrics.get("disparate_impact"))

        if isinstance(group_summary, dict) and group_summary:
            gs_table = (
                pd.DataFrame.from_dict(group_summary, orient="index")
                .reset_index()
                .rename(columns={"index": "group"})
            )
            st.dataframe(gs_table, use_container_width=True, hide_index=True)

    with section_card("Fairness-Accuracy Tradeoff", code="MOD-104.TRD", icon="🎚"):
        st.caption("Tune the constraint and review real-time trend updates.")
        fairness_constraint = st.slider(
            "Fairness Constraint",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.get("mod104_fairness_constraint", 0.60)),
            step=0.01,
            key="mod104_fairness_constraint",
        )
        st.markdown(f"**Current value:** `{fairness_constraint:.2f}`")

        baseline_accuracy = _as_float(metrics, "accuracy", default=0.90)
        baseline_fairness = 1.0 - abs(_as_float(metrics, "statistical_parity_difference", default=0.15))
        tradeoff_df = _tradeoff_frame(fairness_constraint, baseline_accuracy, baseline_fairness)
        st.altair_chart(_tradeoff_chart(tradeoff_df), use_container_width=True)

    with section_card("Mitigation Actions", code="MOD-104.MIT", icon="🧪"):
        m1, m2, m3 = st.columns(3)
        with m1:
            if st.button("Reweight Dataset", use_container_width=True):
                st.session_state["cf_mitigation_applied"] = True
                log_event(MODULE_CODE, "Mitigation selected", level="INFO", detail="Reweight Dataset")
                st.success("Reweighting strategy queued.")
        with m2:
            if st.button("Threshold Adjustment", use_container_width=True):
                st.session_state["cf_mitigation_applied"] = True
                log_event(MODULE_CODE, "Mitigation selected", level="INFO", detail="Threshold Adjustment")
                st.success("Threshold adjustment strategy queued.")
        with m3:
            if st.button("Equalized Odds", use_container_width=True):
                st.session_state["cf_mitigation_applied"] = True
                log_event(MODULE_CODE, "Mitigation selected", level="INFO", detail="Equalized Odds Post-Processing")
                st.success("Equalized-odds strategy queued.")

    with section_card("Report Export", code="MOD-104.RPT", icon="🧾"):
        report_md = result.get("report_markdown", "")
        executive_md = generate_report(result)
        combined_md = executive_md + "\n\n---\n\n" + report_md
        session_identifier = str(st.session_state.get("cf_session_id", "UNKNOWN-SESSION"))
        pdf_bytes = generate_pdf_report(
            result,
            session_identifier=session_identifier,
            compliance_status=compliance_status,
            title="CFAudit Industrial Compliance Report",
        )
        is_pdf = bool(pdf_bytes[:4] == b"%PDF")

        with st.expander("Executive Narrative", expanded=True):
            st.markdown(executive_md)
        with st.expander("Backend Detailed Report", expanded=False):
            st.markdown(report_md or "_No backend report text returned._")
        st.download_button(
            "Download Branded Audit Trail (.pdf)",
            data=pdf_bytes,
            file_name=(
                f"cfaudit_audit_trail_{session_identifier}.pdf"
                if is_pdf
                else f"cfaudit_audit_trail_{session_identifier}.txt"
            ),
            mime="application/pdf" if is_pdf else "text/plain",
            use_container_width=True,
        )
        st.download_button(
            "Download Executive Report (.md)",
            data=combined_md.encode("utf-8"),
            file_name="cfaudit_executive_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "Download Raw Result (.json)",
            data=json.dumps(result, indent=2),
            file_name="cfaudit_result.json",
            mime="application/json",
            use_container_width=True,
        )
        if not is_pdf:
            st.caption("Install `fpdf2` to enable binary PDF output in this workspace.")

    section_header("Execution Log", code="MOD-104.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=16)


render()
