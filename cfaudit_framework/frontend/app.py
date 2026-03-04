"""Single-entry linear workflow for the AI Governance audit experience."""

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
          max-width: 1100px;
          padding-top: 1.4rem;
          padding-bottom: 2rem;
        }
        .landing-wrap {
          text-align: center;
          max-width: 800px;
          margin: 9vh auto 0 auto;
          padding: 1.6rem 1.2rem;
        }
        .landing-title {
          font-size: 2.3rem;
          font-weight: 800;
          line-height: 1.25;
        }
        .landing-sub {
          margin-top: 0.2rem;
          font-size: 1.05rem;
          opacity: 0.88;
        }
        .landing-rule {
          border: none;
          border-top: 1px solid rgba(248, 250, 252, 0.35);
          margin: 1rem auto;
          width: 86%;
        }
        .step-pill {
          display: inline-block;
          padding: 0.18rem 0.65rem;
          border-radius: 999px;
          border: 1px solid rgba(248, 250, 252, 0.25);
          font-size: 0.82rem;
          margin-bottom: 0.4rem;
        }
        .stButton > button {
          min-height: 52px !important;
          font-size: 1.05rem !important;
          font-weight: 700 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_landing() -> None:
    c1, c2, c3 = st.columns([1, 2.2, 1])
    with c2:
        st.markdown(
            """
            <div class="landing-wrap">
              <div class="landing-title">AI Governance &amp; Bias Audit Platform</div>
              <div class="landing-sub">Enterprise Responsible AI Evaluation System</div>
              <hr class="landing-rule" />
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Run a structured, end-to-end responsible AI audit workflow.")
        st.caption("Upload, configure, evaluate, mitigate, and export compliance-ready reports.")
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Start New Audit", type="primary", use_container_width=True):
            st.session_state["wf_started"] = True
            st.session_state["wf_step"] = 1
            st.rerun()


def _render_header(step: int) -> None:
    st.title("AI Governance & Bias Audit Platform")
    st.subheader("Enterprise Responsible AI Evaluation System")
    st.markdown(
        f"<div class='step-pill'>Step {step} of 6 - {STEP_TITLES.get(step, 'Workflow')}</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)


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

    if not bool(st.session_state.get("wf_started")):
        _render_landing()
        return

    step = int(st.session_state.get("wf_step", 1))
    step = max(1, min(6, step))
    st.session_state["wf_step"] = step

    _render_header(step)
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


if __name__ == "__main__":
    main()
