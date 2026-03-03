"""Frontend Streamlit launcher."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


_CFAUDIT_ROOT = Path(__file__).resolve().parents[1]
if str(_CFAUDIT_ROOT) not in sys.path:
    sys.path.insert(0, str(_CFAUDIT_ROOT))

from frontend.components.theme import (
    MODULE_REGISTRY,
    apply_theme,
    auto_ping_backend,
    log_event,
    render_connection_badge,
    render_execution_log,
    render_quality_gates,
    render_key_value_table,
    render_sidebar,
    render_workflow_blueprint,
    section_card,
    section_header,
    set_module_progress,
    set_shell_context,
    stage_index_from_progress,
    workspace_header,
)
from frontend.services.api_client import APIClient

try:
    from streamlit_lottie import st_lottie

    _HAS_LOTTIE = True
except Exception:
    _HAS_LOTTIE = False


def _module_catalog() -> pd.DataFrame:
    descriptions = {
        "SYS-000": "System landing workspace and session control surface.",
        "MOD-101": "Model artifact scoring, output diagnostics, and inference review.",
        "MOD-102": "Cross-modal bias probes for text, image, and embedding artifacts.",
        "MOD-103": "Causal graph generation, treatment effect estimation, and counterfactual checks.",
        "MOD-104": "Fairness diagnostics, group-level metrics, and governance reporting.",
        "MOD-105": "Backend endpoint validation and reproducible integration snippets.",
        "DOC-201": "System architecture and technical documentation for the end-to-end audit stack.",
        "DOC-202": "Final-year execution roadmap with milestones, evaluation, and viva preparation.",
    }
    return pd.DataFrame(
        [
            {
                "module_code": item["code"],
                "module_name": item["name"],
                "source_path": item["path"],
                "purpose": descriptions.get(item["code"], ""),
            }
            for item in MODULE_REGISTRY
        ]
    )


def _health_lottie() -> dict[str, Any]:
    """Minimal heartbeat pulse animation used for control-center health signal."""
    return {
        "v": "5.8.1",
        "fr": 30,
        "ip": 0,
        "op": 90,
        "w": 320,
        "h": 180,
        "nm": "health-pulse",
        "ddd": 0,
        "assets": [],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "pulse",
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [160, 90, 0]},
                    "a": {"a": 0, "k": [0, 0, 0]},
                    "s": {
                        "a": 1,
                        "k": [
                            {"t": 0, "s": [82, 82, 100]},
                            {"t": 25, "s": [104, 104, 100]},
                            {"t": 45, "s": [82, 82, 100]},
                            {"t": 70, "s": [100, 100, 100]},
                            {"t": 90, "s": [82, 82, 100]},
                        ],
                    },
                },
                "shapes": [
                    {
                        "ty": "gr",
                        "it": [
                            {"ty": "el", "p": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [120, 120]}},
                            {"ty": "fl", "c": {"a": 0, "k": [0.231, 0.51, 0.965, 1]}, "o": {"a": 0, "k": 100}, "r": 1},
                            {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}},
                        ],
                    }
                ],
                "ip": 0,
                "op": 90,
                "st": 0,
                "bm": 0,
            }
        ],
    }


def main() -> None:
    st.set_page_config(
        page_title="AI Fairness Audit Platform",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()
    render_sidebar(active_path="app.py", module_code="SYS-000", module_name="Control Center")
    set_module_progress("SYS-000", 100)
    set_shell_context(
        project_name="AI Governance Framework v2.0",
        model_name=str(st.session_state.get("model_audit_model_name", "loan_v1.pkl")),
        user_role="Admin",
    )
    workspace_header(
        "SYS-000",
        "AI Fairness Audit Control Center",
        "Regulatory-facing analytical workspace for structured governance validation.",
    )

    if "cf_control_center_boot" not in st.session_state:
        log_event("SYS-000", "Control center initialized", level="INFO", detail="Workspace shell loaded")
        st.session_state["cf_control_center_boot"] = True

    endpoint_key = "SYS-000_backend_url"
    api_key_key = "SYS-000_api_key"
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
    health_status = auto_ping_backend(client, cache_key="SYS-000_health_cache", ttl_seconds=8.0)

    with section_card("Platform Health Signal", code="SYS-000.HLT", icon="🫀"):
        top_left, top_right = st.columns([1.6, 1], vertical_alignment="center")
        with top_left:
            render_connection_badge(base_url=base_url, status=health_status)
            if st.button("Refresh Connection Signal", use_container_width=True):
                st.session_state.pop("SYS-000_health_cache", None)
                health_status = auto_ping_backend(client, cache_key="SYS-000_health_cache", ttl_seconds=0.0)
                render_connection_badge(base_url=base_url, status=health_status)
            if st.button("Check Backend Health", use_container_width=True):
                payload = client.health()
                st.json(payload)
                level = "INFO" if "error" not in payload else "WARN"
                log_event("SYS-000", "Backend health check", level=level, detail=str(payload))
        with top_right:
            if bool(health_status.get("online")) and _HAS_LOTTIE:
                st_lottie(_health_lottie(), height=180, key="sys_health_pulse")
            else:
                st.markdown(
                    """
                    <div style="display:flex;align-items:center;justify-content:center;height:180px;">
                      <div style="width:34px;height:34px;border-radius:999px;background:#EF4444;animation:cf-pulse 1.4s ease-out infinite;"></div>
                    </div>
                    <style>
                      @keyframes cf-pulse {
                        0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.45); }
                        70% { box-shadow: 0 0 0 18px rgba(239,68,68,0); }
                        100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
                      }
                    </style>
                    """,
                    unsafe_allow_html=True,
                )

    with section_card("Module Catalog", code="SYS-000.DIR", icon="🧭"):
        st.dataframe(_module_catalog(), use_container_width=True, hide_index=True)

    overall_progress = int(sum(st.session_state.get("cf_module_progress", {}).values()) / max(len(MODULE_REGISTRY), 1))
    with section_card("Program Blueprint", code="SYS-000.PGM", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Foundation", "Control center, module shell, and health visibility."),
                ("Audit Development", "Model, multimodal, causal, and fairness implementations."),
                ("Evidence Packaging", "Execution logs, exports, and compliance artifacts."),
                ("Documentation", "Architecture and project roadmap for evaluation."),
                ("Final Submission", "Demo script, report, and reproducibility checklist."),
            ],
            active_stage=stage_index_from_progress(overall_progress, 5),
        )
        render_quality_gates(
            [
                ("Core Audit Modules Ready", all(st.session_state.get("cf_module_progress", {}).get(code, 0) >= 60 for code in ["MOD-101", "MOD-102", "MOD-103", "MOD-104"])),
                ("Integration Module Ready", st.session_state.get("cf_module_progress", {}).get("MOD-105", 0) >= 60),
                ("Documentation Complete", True),
                ("Health Monitoring Online", bool(health_status.get("online"))),
            ]
        )

    with section_card("Operating Protocol", code="SYS-000.SOP", icon="📋"):
        st.markdown(
            "\n".join(
                [
                    "1. Select a module from the left directory and load the corresponding dataset or model artifact.",
                    "2. Configure technical parameters explicitly before execution to preserve reproducibility.",
                    "3. Run analysis modules and review generated metrics, distribution outputs, and risk annotations.",
                    "4. Export report artifacts and archive raw JSON results for compliance records.",
                ]
            )
        )

    with section_card("Session Snapshot", code="SYS-000.SSN", icon="🧾"):
        render_key_value_table(
            [
                ("Platform Label", "CFAudit Framework"),
                ("Workspace Class", "Research Validation and Compliance Engineering"),
                ("Current UTC Time", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")),
                ("Navigation Model", "Module-indexed multipage workspace"),
            ],
            left_header="System Field",
            right_header="Current Value",
        )

    section_header("Execution Trace", code="SYS-000.LOG")
    render_execution_log(module_code=None, limit=14, title="Session Execution Log")


if __name__ == "__main__":
    main()
