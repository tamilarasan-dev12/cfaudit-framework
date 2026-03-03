"""Page: Model Audit."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from frontend.components.data_preview import render_data_preview
from frontend.components.metrics_display import dataset_profile, show_metrics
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


MODULE_CODE = "MOD-101"
MODULE_NAME = "Model Audit"


def _prediction_chart(out_df: pd.DataFrame) -> None:
    if out_df.empty or "y_pred" not in out_df.columns:
        st.info("Prediction values are not available.")
        return
    pred_counts = (
        out_df["y_pred"]
        .astype(str)
        .value_counts()
        .rename_axis("prediction")
        .reset_index(name="count")
    )
    chart = (
        alt.Chart(pred_counts)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#3B82F6")
        .encode(
            x=alt.X("prediction:N", title="Prediction"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=[alt.Tooltip("prediction:N"), alt.Tooltip("count:Q")],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)


def _probability_chart(out_df: pd.DataFrame) -> None:
    if out_df.empty or "y_prob" not in out_df.columns:
        st.info("Probability scores are not available.")
        return
    prob = pd.to_numeric(out_df["y_prob"], errors="coerce")
    prob = prob[prob.notna()]
    if prob.empty:
        st.info("Probability scores could not be parsed.")
        return
    bins = np.linspace(0.0, 1.0, 11)
    hist = pd.cut(prob, bins=bins, include_lowest=True).value_counts().sort_index()
    hist_df = hist.rename_axis("bin").reset_index(name="count")
    hist_df["bin"] = hist_df["bin"].astype(str)
    chart = (
        alt.Chart(hist_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#10B981")
        .encode(
            x=alt.X("bin:N", title="Probability Bin", axis=alt.Axis(labelAngle=-25, labelLimit=180)),
            y=alt.Y("count:Q", title="Count"),
            tooltip=[alt.Tooltip("bin:N", title="Bin"), alt.Tooltip("count:Q", title="Count")],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)


def _confusion_matrix_chart(out_df: pd.DataFrame, label_col: str | None) -> None:
    if out_df.empty or not label_col or label_col not in out_df.columns or "y_pred" not in out_df.columns:
        st.info("Confusion matrix requires both actual label and prediction columns in preview data.")
        return
    cm = (
        pd.crosstab(
            out_df[label_col].astype(str),
            out_df["y_pred"].astype(str),
            rownames=["actual"],
            colnames=["predicted"],
        )
        .reset_index()
        .melt(id_vars="actual", var_name="predicted", value_name="count")
    )
    heatmap = (
        alt.Chart(cm)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("predicted:N", title="Predicted"),
            y=alt.Y("actual:N", title="Actual"),
            color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"), title="Count"),
            tooltip=[
                alt.Tooltip("actual:N", title="Actual"),
                alt.Tooltip("predicted:N", title="Predicted"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(height=320)
    )
    text = alt.Chart(cm).mark_text(fontSize=12).encode(
        x="predicted:N",
        y="actual:N",
        text=alt.Text("count:Q"),
        color=alt.condition(alt.datum.count > cm["count"].mean(), alt.value("white"), alt.value("#0F172A")),
    )
    st.altair_chart(heatmap + text, use_container_width=True)


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/01_model_audit.py", module_code=MODULE_CODE, module_name=MODULE_NAME)
    set_module_progress(MODULE_CODE, 16 if not st.session_state.get("model_audit_result") else 100)
    set_shell_context(
        model_name=str(st.session_state.get("model_audit_model_name", "loan_v1.pkl")),
        user_role="Admin",
    )
    workspace_header(
        MODULE_CODE,
        "Model Inference Audit Workspace",
        "Structured scoring diagnostics with card-based metrics, visual distributions, and traceable outputs.",
    )

    progress_pct = int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0))
    blueprint_stage = stage_index_from_progress(progress_pct, 5)
    with section_card("Structured Workflow Blueprint", code="MOD-101.STR", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Dataset Intake", "Upload and profile source audit dataset."),
                ("Model Wiring", "Bind model artifact and feature schema."),
                ("Inference Execution", "Run backend scoring for reproducible output."),
                ("Diagnostic Review", "Inspect metrics, distributions, and matrix outputs."),
                ("Audit Packaging", "Export scored data and log-backed evidence."),
            ],
            active_stage=blueprint_stage,
        )
        render_quality_gates(
            [
                ("Dataset Uploaded", bool(st.session_state.get("model_audit_csv"))),
                ("Model Artifact Ready", bool(st.session_state.get("model_audit_model"))),
                ("Inference Completed", bool(st.session_state.get("model_audit_result"))),
                ("Export Available", bool(st.session_state.get("model_audit_result"))),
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
            st.session_state["mod101_health_checked"] = True
            log_event(MODULE_CODE, "Backend health check", level=level, detail=str(health))

    with section_card("Input Artifacts", code="MOD-101.INP", icon="📥"):
        up_left, up_right = st.columns([1.5, 1])
        with up_left:
            df, csv_bytes, csv_name = upload_csv_widget(
                label="Upload scoring dataset (CSV)",
                key="model_audit_csv",
            )
        with up_right:
            model_file = st.file_uploader("Upload model artifact", type=["joblib", "pkl"], key="model_audit_model")
            st.caption("Accepted model formats: `.joblib`, `.pkl`")

    if df is None or csv_bytes is None or csv_name is None:
        st.info("Upload a CSV dataset to configure features and run the inference audit.")
        section_header("Execution Log", code="MOD-101.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=10)
        return

    with section_card("Dataset Review", code="MOD-101.DAT", icon="🧾"):
        dataset_profile(df)
        set_module_progress(MODULE_CODE, max(int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0)), 45))
        render_data_preview(df, key_prefix="mod101_data_preview", preview_rows=1200)

    cols = list(df.columns)
    with section_card("Inference Configuration", code="MOD-101.CFG", icon="🎛"):
        label_col = st.selectbox("Label column (optional)", options=[""] + cols, index=0)
        default_features = [c for c in cols if c != label_col]
        feature_cols = st.multiselect("Feature columns", options=cols, default=default_features)

    if model_file is None:
        st.warning("Upload a model file to run inference.")
        section_header("Execution Log", code="MOD-101.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=10)
        return

    st.session_state["model_audit_model_name"] = model_file.name
    set_shell_context(model_name=model_file.name)

    if not feature_cols:
        st.warning("Select at least one feature column.")
        section_header("Execution Log", code="MOD-101.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=10)
        return

    with section_card("Execution Controls", code="MOD-101.EXE", icon="🚀"):
        run_col, note_col = st.columns([1, 2])
        with run_col:
            run_infer = st.button("Run Inference Audit", type="primary", use_container_width=True)
        with note_col:
            render_badges([badge("PREVIEW OUTPUT", "warn"), badge("SERVER-SIDE SCORING", "ok")])

    if run_infer:
        log_event(
            MODULE_CODE,
            "Inference run started",
            level="INFO",
            detail=f"dataset={csv_name}, model={model_file.name or 'model.joblib'}",
        )
        with st.spinner("Running model inference..."):
            try:
                payload = client.model_infer(
                    model_bytes=model_file.getvalue(),
                    model_filename=model_file.name or "model.joblib",
                    csv_bytes=csv_bytes,
                    csv_filename=csv_name,
                    feature_cols=feature_cols,
                    label_col=label_col or None,
                )
            except Exception as exc:
                log_event(MODULE_CODE, "Inference run failed", level="RISK", detail=str(exc))
                st.error(str(exc))
                section_header("Execution Log", code="MOD-101.LOG")
                render_execution_log(module_code=MODULE_CODE, limit=12)
                return

        st.session_state["model_audit_result"] = payload
        st.session_state["model_audit_label_col"] = label_col or None
        set_module_progress(MODULE_CODE, 100)
        log_event(MODULE_CODE, "Inference run completed", level="INFO", detail=f"rows_scored={payload.get('n_rows', 'n/a')}")

    payload = st.session_state.get("model_audit_result")
    if not payload:
        section_header("Execution Log", code="MOD-101.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=12)
        return

    preview = payload.get("preview", [])
    out_df = pd.DataFrame(preview) if preview else pd.DataFrame()
    metrics = payload.get("metrics", {})
    n_rows = payload.get("n_rows", 0)

    with section_card("Executive Summary", code="MOD-101.SUM", icon="📄"):
        summary_rows = [
            ("Rows Scored", f"{int(n_rows):,}" if isinstance(n_rows, (int, float)) else str(n_rows)),
            ("Preview Rows Returned", f"{len(out_df):,}"),
            ("Model Artifact", model_file.name or "model.joblib"),
        ]
        if not out_df.empty and "y_pred" in out_df.columns:
            pred_positive_rate = float((out_df["y_pred"] == 1).mean())
            summary_rows.append(("Predicted Positive Rate (preview)", f"{pred_positive_rate:.2%}"))
        render_key_value_table(summary_rows, left_header="Summary Field", right_header="Observed Value")
        render_status_indicators(
            [
                ("✅", "Audit Complete"),
                ("📦", "Scored Preview Ready"),
                ("🔍", "Interpretability Pending"),
                ("🧾", "Trace Logged"),
            ]
        )

    with section_card("Model Performance", code="MOD-101.MET", icon="📊"):
        show_metrics(metrics)

    with section_card("Prediction Distributions", code="MOD-101.DST", icon="📈"):
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Prediction class distribution")
            _prediction_chart(out_df)
        with c2:
            st.caption("Probability histogram")
            _probability_chart(out_df)

    with section_card("Confusion Matrix", code="MOD-101.CMX", icon="🧮"):
        label_name = st.session_state.get("model_audit_label_col")
        _confusion_matrix_chart(out_df, label_name)

    with section_card("Scored Data Preview", code="MOD-101.OUT", icon="🧠"):
        if out_df.empty:
            st.info("No scored preview available.")
        else:
            st.dataframe(out_df, use_container_width=True)
            st.download_button(
                "Download Scored Preview (CSV)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_preview.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with section_card("Raw Backend Payload", code="MOD-101.JSON", icon="🧩"):
        with st.expander("View JSON", expanded=False):
            st.json(payload)

    section_header("Execution Log", code="MOD-101.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=12)


render()
