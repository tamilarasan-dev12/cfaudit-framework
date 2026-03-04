"""Step 6: Audit report and export."""
from __future__ import annotations

from typing import Any

import streamlit as st

from cfaudit_framework.frontend.components.report_generator import generate_pdf_report
from cfaudit_framework.frontend.workflow.common import go_to_step, reset_workflow_state, to_pretty_json


def _build_export_payload() -> dict[str, Any]:
    run_result = st.session_state.get("wf_run_result") or {}
    fairness = run_result.get("fairness", {}) if isinstance(run_result, dict) else {}
    mitigation_payload = st.session_state.get("wf_mitigation_payload")

    export_source = "base"
    export_data: dict[str, Any]
    if isinstance(mitigation_payload, dict) and isinstance(mitigation_payload.get("mitigated"), dict):
        mitigated = mitigation_payload["mitigated"]
        export_source = "mitigated"
        export_data = {
            "n_rows": fairness.get("n_rows"),
            "protected_col": run_result.get("protected_col"),
            "metrics": mitigated.get("metrics", {}),
            "group_summary": mitigated.get("group_summary", {}),
            "report_markdown": mitigated.get("report_markdown", ""),
        }
    else:
        export_data = fairness if isinstance(fairness, dict) else {}

    return {
        "session_id": str(st.session_state.get("wf_session_id", "UNKNOWN")),
        "export_source": export_source,
        "report": export_data,
        "run_result": run_result,
        "mitigation_payload": mitigation_payload,
    }


def render_report() -> None:
    st.subheader("Step 6: Report")
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(148,163,184,0.28);'>", unsafe_allow_html=True)

    run_result = st.session_state.get("wf_run_result")
    if not isinstance(run_result, dict):
        st.warning("Run the audit first.")
        if st.button("Back to Upload", use_container_width=True):
            go_to_step(1)
        return

    export_bundle = _build_export_payload()
    report = export_bundle.get("report", {})
    risk_level = str((run_result or {}).get("risk_level", "INFO"))
    risk_score = run_result.get("ai_risk_score", 0.0)
    mitigation_payload = st.session_state.get("wf_mitigation_payload")
    compliance_status = (
        "Compliant"
        if risk_level == "LOW"
        else "Under Review"
        if risk_level == "MODERATE"
        else "Re-Audit Required"
    )
    pdf_bytes = generate_pdf_report(
        report if isinstance(report, dict) else {},
        session_identifier=str(st.session_state.get("wf_session_id", "UNKNOWN")),
        compliance_status=compliance_status,
        title="CFAudit Compliance Report",
    )
    is_pdf = bool(pdf_bytes[:4] == b"%PDF")

    left, center, right = st.columns([1, 1.8, 1])
    with center:
        with st.container(border=True):
            st.markdown("<h2 style='text-align:center;'>Audit Complete</h2>", unsafe_allow_html=True)
            st.markdown(
                f"<p style='text-align:center;font-weight:700;'>AI Risk Score: {float(risk_score):.1f} ({risk_level.title()})</p>",
                unsafe_allow_html=True,
            )
            st.markdown("---")
            bias_detected = risk_level.upper() in {"HIGH", "MODERATE"}
            mitigation_applied = isinstance(mitigation_payload, dict)
            checks = [
                ("Bias Detected", bias_detected),
                ("Mitigation Applied", mitigation_applied),
                ("Report Generated", True),
            ]
            for label, passed in checks:
                icon = "✔" if passed else "○"
                st.write(f"{icon} {label}")

            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name=f"cfaudit_report_{st.session_state.get('wf_session_id', 'UNKNOWN')}.pdf"
                if is_pdf
                else f"cfaudit_report_{st.session_state.get('wf_session_id', 'UNKNOWN')}.txt",
                mime="application/pdf" if is_pdf else "text/plain",
                use_container_width=True,
            )
            st.download_button(
                "Export JSON",
                data=to_pretty_json(export_bundle),
                file_name="cfaudit_results_bundle.json",
                mime="application/json",
                use_container_width=True,
            )
            if st.button("Start New Audit", use_container_width=True, type="primary"):
                reset_workflow_state()
                st.rerun()
