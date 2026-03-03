"""Page: System Documentation."""
from __future__ import annotations

import streamlit as st

from frontend.components.theme import (
    apply_theme,
    log_event,
    render_execution_log,
    render_key_value_table,
    render_sidebar,
    section_card,
    section_header,
    set_module_progress,
    set_shell_context,
    workspace_header,
)


MODULE_CODE = "DOC-201"
MODULE_NAME = "Documentation"


def _architecture_diagram() -> str:
    return """
digraph CFAuditArchitecture {
  rankdir=LR;
  graph [fontsize=10, fontname="Helvetica"];
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#94A3B8", fillcolor="#E2E8F0"];
  edge [fontname="Helvetica", fontsize=9, color="#475569"];

  Streamlit [label="Streamlit Frontend\\n(frontend/app.py + pages)"];
  FastAPI [label="FastAPI Backend\\n(REST Endpoints)"];
  Core [label="CFAudit Core Logic\\n(Fairness + Causal + Multimodal)"];
  Models [label="Model Artifacts\\n(.pkl/.joblib)", shape=cylinder, fillcolor="#D1FAE5"];
  Data [label="Datasets\\n(CSV Inputs)", shape=cylinder, fillcolor="#DBEAFE"];
  Reports [label="Audit Artifacts\\n(JSON / MD / PDF)", shape=cylinder, fillcolor="#FDE68A"];

  Streamlit -> FastAPI [label="HTTP / JSON / multipart"];
  Data -> Streamlit [label="Upload"];
  Models -> Streamlit [label="Upload"];
  FastAPI -> Core [label="Invoke modules"];
  Core -> FastAPI [label="Metrics + Findings"];
  FastAPI -> Streamlit [label="Response payloads"];
  Streamlit -> Reports [label="Export trail"];
}
"""


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/06_documentation.py", module_code=MODULE_CODE, module_name=MODULE_NAME)
    set_module_progress(MODULE_CODE, 100)
    set_shell_context(user_role="Admin")
    workspace_header(
        MODULE_CODE,
        "System Architecture Documentation",
        "Reference view of frontend-backend-core integration and audit artifact lifecycle.",
    )

    if "doc201_boot" not in st.session_state:
        log_event(MODULE_CODE, "Documentation module opened", level="INFO", detail="Architecture reference loaded")
        st.session_state["doc201_boot"] = True

    with section_card("Architecture Diagram", code="DOC-201.ARCH", icon="🏗"):
        st.graphviz_chart(_architecture_diagram(), use_container_width=True)

    with section_card("Interface Contracts", code="DOC-201.IO", icon="🔗"):
        render_key_value_table(
            [
                ("Frontend Runtime", "Streamlit multipage workspace"),
                ("Backend Transport", "FastAPI REST over HTTP"),
                ("Primary Inbound", "CSV datasets, model artifacts"),
                ("Primary Outbound", "Metrics JSON, executive markdown, branded PDF"),
                ("Session Tracking", "CFA-YYYYMMDD-XXXXXX identifier"),
            ],
            left_header="Contract Field",
            right_header="Current Specification",
        )

    section_header("Execution Log", code="DOC-201.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=10)


render()
