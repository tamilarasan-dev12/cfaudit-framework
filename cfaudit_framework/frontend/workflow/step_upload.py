"""Step 1: Upload assets."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from cfaudit_framework.frontend.workflow.common import go_to_step


def render_upload() -> None:
    st.subheader("Step 1 of 6 - Upload Assets")
    st.caption("Upload model and dataset, then select target and protected attributes.")
    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.caption("Upload Model")
            model_file = st.file_uploader("Model (.pkl / .joblib)", type=["pkl", "joblib"], key="wf_upload_model")
            if model_file is not None:
                st.session_state["wf_model_bytes"] = model_file.getvalue()
                st.session_state["wf_model_name"] = model_file.name or "model.joblib"
                st.success("Model uploaded.")

    with col_right:
        with st.container(border=True):
            st.caption("Upload Dataset")
            dataset_file = st.file_uploader("Dataset (.csv)", type=["csv"], key="wf_upload_dataset")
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
    target_col = st.selectbox("Select Target Column", options=cols, index=default_target, key="wf_target_col_select")
    st.session_state["wf_target_col"] = target_col

    default_protected: list[str] = []
    existing = [c for c in st.session_state.get("wf_protected_attrs", []) if c in cols and c != target_col]
    if existing:
        default_protected = existing
    elif len(cols) > 1:
        fallback = next((c for c in cols if c != target_col), None)
        if fallback:
            default_protected = [fallback]

    protected_attrs = st.multiselect(
        "Select Protected Attribute(s)",
        options=[c for c in cols if c != target_col],
        default=default_protected,
        key="wf_protected_attrs_select",
    )
    st.session_state["wf_protected_attrs"] = list(protected_attrs)

    st.markdown("<br>", unsafe_allow_html=True)
    can_continue = (
        bool(st.session_state.get("wf_model_bytes"))
        and bool(st.session_state.get("wf_dataset_df") is not None)
        and bool(st.session_state.get("wf_target_col"))
        and bool(st.session_state.get("wf_protected_attrs"))
    )
    if st.button("Continue", use_container_width=True, type="primary", disabled=not can_continue):
        go_to_step(2)
