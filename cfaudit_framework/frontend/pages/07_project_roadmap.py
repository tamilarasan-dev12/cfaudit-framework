"""Page: Final Year Project Roadmap."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from frontend.components.theme import (
    apply_theme,
    render_execution_log,
    render_key_value_table,
    render_quality_gates,
    render_sidebar,
    render_workflow_blueprint,
    section_card,
    section_header,
    set_module_progress,
    set_shell_context,
    workspace_header,
)

try:
    import plotly.express as px

    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False


MODULE_CODE = "DOC-202"
MODULE_NAME = "Project Roadmap"


def _milestone_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "phase": "Phase 1: Problem Framing",
                "start": "2026-01-15",
                "end": "2026-02-05",
                "owner": "Frontend + Research",
                "deliverable": "Scope doc, baseline fairness metrics",
            },
            {
                "phase": "Phase 2: Core Module Build",
                "start": "2026-02-06",
                "end": "2026-03-10",
                "owner": "Backend + Frontend",
                "deliverable": "MOD-101 to MOD-104 workflows",
            },
            {
                "phase": "Phase 3: UI/UX Professionalization",
                "start": "2026-03-11",
                "end": "2026-03-28",
                "owner": "Frontend",
                "deliverable": "Glass UI, advanced charts, structured runbooks",
            },
            {
                "phase": "Phase 4: Validation & Reporting",
                "start": "2026-03-29",
                "end": "2026-04-15",
                "owner": "QA + Documentation",
                "deliverable": "PDF audit trail, testing matrix, viva deck",
            },
        ]
    )


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/07_project_roadmap.py", module_code=MODULE_CODE, module_name=MODULE_NAME)
    set_module_progress(MODULE_CODE, 100)
    set_shell_context(user_role="Admin")
    workspace_header(
        MODULE_CODE,
        "Final Year Delivery Roadmap",
        "Structured timeline, evaluation plan, and demo checklist for project submission.",
    )

    with section_card("Execution Blueprint", code="DOC-202.BLP", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Problem Definition", "Finalize research problem and success criteria."),
                ("System Build", "Implement backend logic and module interfaces."),
                ("Professional UX", "Design polished UI with advanced analytics visuals."),
                ("Validation", "Run tests, stress checks, and fairness benchmarks."),
                ("Submission", "Deliver report, demo narrative, and viva responses."),
            ],
            active_stage=4,
        )
        render_quality_gates(
            [
                ("Modules Integrated", True),
                ("UI Professionalized", True),
                ("Documentation Pack", True),
                ("Final Demo Ready", False),
            ]
        )

    with section_card("Milestone Timeline", code="DOC-202.TIM", icon="📅"):
        timeline = _milestone_frame()
        st.dataframe(timeline, use_container_width=True, hide_index=True)
        if _HAS_PLOTLY:
            fig = px.timeline(
                timeline,
                x_start="start",
                x_end="end",
                y="phase",
                color="owner",
                hover_data=["deliverable"],
                title="Project Timeline",
            )
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(height=360, margin={"l": 20, "r": 20, "t": 48, "b": 20})
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with section_card("Evaluation Matrix", code="DOC-202.EVL", icon="🧪"):
        render_key_value_table(
            [
                ("Technical Depth", "Causal + fairness + multimodal coverage"),
                ("Engineering Quality", "Modular architecture, logs, reproducibility"),
                ("UI/UX Professionalism", "Structured dashboards and interactive analytics"),
                ("Research Validation", "Metric interpretation and mitigation reasoning"),
                ("Artifact Strength", "Branded report and compliance trail"),
            ],
            left_header="Assessment Axis",
            right_header="Evidence in Project",
        )

    with section_card("Viva Readiness Checklist", code="DOC-202.VIV", icon="🎓"):
        today = date.today().isoformat()
        render_key_value_table(
            [
                ("Latest Rehearsal Date", today),
                ("3-Minute Elevator Pitch", "Pending final rehearsal"),
                ("Architecture Explanation", "Ready"),
                ("Bias Mitigation Justification", "Ready"),
                ("Live Demo Script", "Drafted"),
            ],
            left_header="Checklist Item",
            right_header="Current Status",
        )

    section_header("Execution Log", code="DOC-202.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=10)


render()
