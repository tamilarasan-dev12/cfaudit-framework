"""Single-entry guided workflow for AI Governance and Bias Audit."""

from __future__ import annotations

import streamlit as st

from cfaudit_framework.frontend.services.api_client import APIClient
from cfaudit_framework.frontend.workflow.common import STEP_TITLES, init_workflow_state
from cfaudit_framework.frontend.workflow.step_configure import render_configure
from cfaudit_framework.frontend.workflow.step_mitigation import render_mitigation
from cfaudit_framework.frontend.workflow.step_report import render_report
from cfaudit_framework.frontend.workflow.step_results import render_results
from cfaudit_framework.frontend.workflow.step_run import render_run
from cfaudit_framework.frontend.workflow.step_upload import render_upload


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stSidebarNav"] { display: none; }
        .block-container {
          max-width: 1140px;
          padding-top: 1.1rem;
          padding-bottom: 1.8rem;
        }
        .workflow-shell {
          border: 1px solid rgba(248, 250, 252, 0.20);
          border-radius: 14px;
          background: linear-gradient(120deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95));
          padding: 1rem 1.1rem 0.9rem 1.1rem;
        }
        .workflow-title {
          font-size: 1.4rem;
          font-weight: 800;
          margin-bottom: 0.12rem;
          letter-spacing: 0.01em;
        }
        .workflow-subtitle {
          opacity: 0.9;
          font-size: 0.92rem;
        }
        .workflow-strip {
          margin-top: 0.72rem;
          display: grid;
          grid-template-columns: repeat(6, minmax(112px, 1fr));
          gap: 0.45rem;
        }
        .workflow-step {
          text-align: center;
          padding: 0.45rem 0.35rem;
          border-radius: 11px;
          border: 1px solid rgba(148, 163, 184, 0.35);
          font-size: 0.8rem;
          font-weight: 700;
          background: rgba(30, 41, 59, 0.58);
        }
        .workflow-step-done {
          border-color: rgba(14, 159, 110, 0.85);
          color: #A7F3D0;
          background: rgba(6, 78, 59, 0.40);
        }
        .workflow-step-active {
          border-color: rgba(37, 99, 235, 0.98);
          background: rgba(37, 99, 235, 0.24);
          color: #DBEAFE;
        }
        .main-area-label {
          margin-top: 0.72rem;
          font-size: 0.76rem;
          letter-spacing: 0.09em;
          text-transform: uppercase;
          opacity: 0.74;
        }
        .landing-card {
          text-align: center;
          border: 1px solid rgba(248, 250, 252, 0.20);
          border-radius: 14px;
          background: rgba(30, 41, 59, 0.58);
          padding: 1.3rem 1.1rem;
        }
        .landing-title {
          font-size: 2rem;
          line-height: 1.15;
          font-weight: 800;
          margin-bottom: 0.35rem;
        }
        .landing-sub {
          font-size: 0.98rem;
          opacity: 0.92;
        }
        .landing-flow {
          margin-top: 0.85rem;
          display: grid;
          grid-template-columns: repeat(5, minmax(92px, 1fr));
          gap: 0.38rem;
        }
        .landing-token {
          border: 1px solid rgba(148, 163, 184, 0.38);
          border-radius: 999px;
          padding: 0.28rem 0.5rem;
          font-size: 0.76rem;
          font-weight: 700;
          background: rgba(15, 23, 42, 0.54);
        }
        .system-footer {
          margin-top: 1rem;
          border: 1px solid rgba(148, 163, 184, 0.34);
          border-radius: 11px;
          padding: 0.52rem 0.76rem;
          display: flex;
          flex-wrap: wrap;
          gap: 0.7rem;
          justify-content: space-between;
          font-size: 0.75rem;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          opacity: 0.9;
          background: rgba(30, 41, 59, 0.42);
        }
        .stButton > button {
          min-height: 48px !important;
          font-size: 0.98rem !important;
          font-weight: 700 !important;
        }
        @media (max-width: 980px) {
          .workflow-strip {
            grid-template-columns: repeat(3, minmax(100px, 1fr));
          }
          .landing-flow {
            grid-template-columns: repeat(2, minmax(120px, 1fr));
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_workflow_strip(active_step: int | None) -> None:
    items: list[str] = ['<div class="workflow-strip">']
    for idx in range(1, 7):
        state_cls = "workflow-step"
        if active_step is not None and idx < active_step:
            state_cls = "workflow-step workflow-step-done"
        elif active_step is not None and idx == active_step:
            state_cls = "workflow-step workflow-step-active"
        label = STEP_TITLES.get(idx, f"Step {idx}")
        items.append(f'<div class="{state_cls}">{label}</div>')
    items.append("</div>")
    st.markdown("".join(items), unsafe_allow_html=True)


def _render_shell_header(active_step: int | None) -> None:
    st.markdown(
        """
        <div class="workflow-shell">
          <div class="workflow-title">AI Governance &amp; Bias Audit Platform</div>
          <div class="workflow-subtitle">Responsible AI Evaluation &amp; Compliance System</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_workflow_strip(active_step=active_step)
    st.markdown("<div class='main-area-label'>Main Content Area</div>", unsafe_allow_html=True)
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28); margin: 0.45rem 0 0.8rem 0;'>", unsafe_allow_html=True)


def _render_landing() -> None:
    st.markdown(
        """
        <div class="landing-card">
          <div class="landing-title">AI Governance &amp; Bias Audit Platform</div>
          <div class="landing-sub">Responsible AI Evaluation &amp; Compliance System</div>
          <div class="landing-flow">
            <div class="landing-token">Upload</div>
            <div class="landing-token">Audit</div>
            <div class="landing-token">Interpret</div>
            <div class="landing-token">Mitigate</div>
            <div class="landing-token">Export</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Start New Audit", type="primary", use_container_width=True):
        st.session_state["wf_started"] = True
        st.session_state["wf_step"] = 1
        st.rerun()

    with st.container(border=True):
        st.caption("Supported Models: sklearn (.pkl/.joblib)")
        st.caption("Fairness Metrics: SPD, DI, EOD")
        st.caption("Explainability: SHAP, LIME")


def _render_footer(step: int) -> None:
    run_state = str(st.session_state.get("wf_run_state", "idle")).upper()
    step_label = "Landing" if step == 0 else STEP_TITLES.get(step, "Workflow")
    backend_url = str(st.session_state.get("wf_backend_url", "http://localhost:8000"))
    session_id = str(st.session_state.get("wf_session_id", "N/A"))
    st.markdown(
        (
            '<div class="system-footer">'
            f"<span>System Status: {run_state}</span>"
            f"<span>Current Stage: {step_label}</span>"
            f"<span>Session: {session_id}</span>"
            f"<span>Backend: {backend_url}</span>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AI Governance & Bias Audit Platform",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_style()
    init_workflow_state()

    with st.sidebar:
        with st.expander("Connection", expanded=False):
            st.text_input("Backend URL", key="wf_backend_url")
            st.text_input("API Key (optional)", key="wf_api_key", type="password")

    started = bool(st.session_state.get("wf_started"))
    step = int(st.session_state.get("wf_step", 1))
    step = max(1, min(6, step))
    st.session_state["wf_step"] = step

    _render_shell_header(active_step=step if started else None)

    if not started:
        _render_landing()
        _render_footer(0)
        return

    client = APIClient(
        base_url=str(st.session_state.get("wf_backend_url", "http://localhost:8000")),
        api_key=str(st.session_state.get("wf_api_key", "")) or None,
    )

    if step == 1:
        render_upload()
    elif step == 2:
        render_configure()
    elif step == 3:
        render_run(client)
    elif step == 4:
        render_results()
    elif step == 5:
        render_mitigation(client)
    else:
        render_report()

    _render_footer(step)


if __name__ == "__main__":
    main()
