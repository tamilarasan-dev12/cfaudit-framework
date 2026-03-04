"""Step 1: Upload assets."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from cfaudit_framework.frontend.workflow.common import go_to_step, infer_prediction_columns


def render_upload() -> None:
    st.subheader("Step 1: Upload Model & Dataset")
    st.caption("Upload model and dataset artifacts, then select the audit columns.")
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28);'>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("**Upload Model**")
            st.caption("Supported: .pkl, .joblib")
            model_file = st.file_uploader("Upload Model (.joblib/.pkl)", type=["pkl", "joblib"], key="wf_upload_model")
            if model_file is not None:
                st.session_state["wf_model_bytes"] = model_file.getvalue()
                st.session_state["wf_model_name"] = model_file.name or "model.joblib"
                st.success("Model uploaded.")

    with col_right:
        with st.container(border=True):
            st.markdown("**Upload Dataset**")
            st.caption("Supported: .csv")
            dataset_file = st.file_uploader("Upload Dataset (.csv)", type=["csv"], key="wf_upload_dataset")
            if dataset_file is not None:
                raw = dataset_file.getvalue()
                try:
                    df = pd.read_csv(io.BytesIO(raw))
                except Exception as exc:
                    st.error(f"Failed to parse CSV: {exc}")
                else:
                    st.session_state["wf_dataset_df"] = df
                    st.session_state["wf_dataset_bytes"] = raw
                    st.session_state["wf_dataset_name"] = dataset_file.name or "dataset.csv"
                    st.success("Dataset uploaded.")

    df = st.session_state.get("wf_dataset_df")
    if not isinstance(df, pd.DataFrame):
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("Continue", disabled=True, use_container_width=True)
        return

    cols = list(df.columns)
    current_target = st.session_state.get("wf_target_col")
    default_target = 0 if current_target not in cols else cols.index(current_target)
    target_col = st.selectbox("Target Column", options=cols, index=default_target, key="wf_target_col_select")
    st.session_state["wf_target_col"] = target_col

    protected_options = [c for c in cols if c != target_col]
    protected_attr: str | None = None
    if protected_options:
        current_protected = (st.session_state.get("wf_protected_attrs") or [None])[0]
        protected_index = 0 if current_protected not in protected_options else protected_options.index(current_protected)
        protected_attr = st.selectbox(
            "Protected Attribute",
            options=protected_options,
            index=protected_index,
            key="wf_protected_attr_select",
        )
        st.session_state["wf_protected_attrs"] = [protected_attr]
    else:
        st.warning("Dataset must include at least one column in addition to target.")
        st.session_state["wf_protected_attrs"] = []

    pred_col, prob_col = infer_prediction_columns(df)
    has_prediction_source = bool(st.session_state.get("wf_model_bytes")) or bool(pred_col or prob_col)
    if not has_prediction_source:
        st.info("Upload a model or include prediction columns (`y_pred` or `y_prob`) in the dataset.")

    st.markdown("<br>", unsafe_allow_html=True)
    can_continue = (
        bool(st.session_state.get("wf_dataset_df") is not None)
        and bool(st.session_state.get("wf_target_col"))
        and bool(protected_attr)
        and has_prediction_source
    )
    if st.button("Continue", use_container_width=True, type="primary", disabled=not can_continue):
        go_to_step(2)
