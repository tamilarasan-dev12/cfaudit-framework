"""Page: API Preview"""
from __future__ import annotations

import textwrap

import streamlit as st

from frontend.components.theme import (
    apply_theme,
    auto_ping_backend,
    log_event,
    render_connection_badge,
    render_execution_log,
    render_quality_gates,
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


MODULE_CODE = "MOD-105"
MODULE_NAME = "API Preview"


def _curl_health(base_url: str, api_key: str) -> str:
    key_header = f' -H "x-api-key: {api_key}"' if api_key else ""
    return f'curl -X GET "{base_url.rstrip("/")}/health"{key_header}'


def _python_health(base_url: str, api_key: str) -> str:
    return textwrap.dedent(
        f"""
        import requests

        url = "{base_url.rstrip('/')}/health"
        headers = {{"x-api-key": "{api_key}"}} if "{api_key}" else {{}}
        r = requests.get(url, headers=headers, timeout=30)
        print(r.status_code, r.json())
        """
    ).strip()


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/05_api_preview.py", module_code=MODULE_CODE, module_name=MODULE_NAME)
    set_module_progress(MODULE_CODE, 100 if st.session_state.get("mod105_health_checked") else 20)
    set_shell_context(user_role="Admin")
    workspace_header(
        MODULE_CODE,
        "API Validation and Integration Workspace",
        "Operational endpoint validation and reproducible connector templates for enterprise deployment paths.",
    )

    progress_pct = int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0))
    blueprint_stage = stage_index_from_progress(progress_pct, 4)
    with section_card("Structured Workflow Blueprint", code="MOD-105.STR", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Endpoint Setup", "Define backend URL and security key."),
                ("Connectivity Validation", "Run health checks and monitor status."),
                ("Integration Templates", "Use production-ready cURL and Python snippets."),
                ("Operational Sign-off", "Archive connectivity evidence in execution log."),
            ],
            active_stage=blueprint_stage,
        )
        render_quality_gates(
            [
                ("Backend URL Defined", bool(st.session_state.get(f"{MODULE_CODE}_backend_url"))),
                ("Health Check Completed", bool(st.session_state.get("mod105_health_checked"))),
                ("Template Ready", True),
                ("Module Sign-off", bool(st.session_state.get("mod105_health_checked"))),
            ]
        )

    with section_card("Connection Parameters", code="MOD-105.CON", icon="🔌"):
        endpoint_key = f"{MODULE_CODE}_backend_url"
        api_key_key = f"{MODULE_CODE}_api_key"
        if endpoint_key not in st.session_state:
            st.session_state[endpoint_key] = "http://localhost:8000"
        if api_key_key not in st.session_state:
            st.session_state[api_key_key] = ""
        c1, c2 = st.columns([1, 1])
        with c1:
            st.text_input("Backend URL", key=endpoint_key)
        with c2:
            st.text_input("API Key (optional)", key=api_key_key, type="password")
        base_url = str(st.session_state.get(endpoint_key, "http://localhost:8000"))
        api_key = str(st.session_state.get(api_key_key, ""))
    client = APIClient(base_url=base_url, api_key=api_key or None)
    health_cache_key = f"{MODULE_CODE}_health_cache"
    health_status = auto_ping_backend(client, cache_key=health_cache_key, ttl_seconds=8.0)

    with section_card("API Templates and Validation", code="MOD-105.TAB", icon="🛡"):
        render_connection_badge(base_url=base_url, status=health_status)
        if st.button("Refresh Connection", use_container_width=True):
            st.session_state.pop(health_cache_key, None)
            health_status = auto_ping_backend(client, cache_key=health_cache_key, ttl_seconds=0.0)
            render_connection_badge(base_url=base_url, status=health_status)
        tabs = st.tabs(["Health Check", "cURL Templates", "Python Templates"])

        with tabs[0]:
            if st.button("Run GET /health", type="primary", use_container_width=True):
                log_event(MODULE_CODE, "Health endpoint check started", level="INFO", detail=base_url.rstrip("/"))
                payload = client.health()
                st.json(payload)
                level = "INFO" if "error" not in payload else "WARN"
                st.session_state["mod105_health_checked"] = True
                set_module_progress(MODULE_CODE, 100)
                log_event(MODULE_CODE, "Health endpoint check completed", level=level, detail=str(payload))

        with tabs[1]:
            st.subheader("Health Endpoint")
            st.code(_curl_health(base_url, api_key), language="bash")
            st.subheader("Fairness Audit Endpoint")
            st.code(
                textwrap.dedent(
                    f"""
                    curl -X POST "{base_url.rstrip('/')}/fairness/audit" \\
                      -H "accept: application/json" \\
                      {"-H \"x-api-key: " + api_key + "\" \\" if api_key else ""}
                      -F "dataset=@sample_audit.csv;type=text/csv" \\
                      -F "protected_col=gender" \\
                      -F "privileged_value=M" \\
                      -F "unprivileged_value=F" \\
                      -F "pred_col=y_pred"
                    """
                ).strip(),
                language="bash",
            )

        with tabs[2]:
            st.subheader("Health Endpoint")
            st.code(_python_health(base_url, api_key), language="python")
            st.subheader("Model Inference Endpoint")
            st.code(
                textwrap.dedent(
                    f"""
                    import requests

                    base_url = "{base_url.rstrip('/')}"
                    headers = {{"x-api-key": "{api_key}"}} if "{api_key}" else {{}}

                    with open("model.joblib", "rb") as model, open("dataset.csv", "rb") as data_file:
                        files = {{
                            "model_file": ("model.joblib", model, "application/octet-stream"),
                            "dataset": ("dataset.csv", data_file, "text/csv"),
                        }}
                        data = {{"feature_cols": "f1,f2,f3", "label_col": "target"}}
                        response = requests.post(
                            f"{{base_url}}/audit/infer",
                            files=files,
                            data=data,
                            headers=headers,
                            timeout=120,
                        )
                        print(response.status_code, response.json())
                    """
                ).strip(),
                language="python",
            )

    section_header("Execution Log", code="MOD-105.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=12)


render()
