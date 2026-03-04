"""Generate concise, publication-oriented summaries from audit results."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

try:
    from fpdf import FPDF

    _HAS_FPDF = True
except Exception:
    _HAS_FPDF = False


def _risk_from_metric(name: str, value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "unknown"
    v = float(value)
    if name == "disparate_impact":
        if 0.8 <= v <= 1.25:
            return "low"
        if 0.7 <= v <= 1.43:
            return "moderate"
        return "high"
    if name in {"statistical_parity_difference", "equal_opportunity_difference", "tpr_gap", "fpr_gap"}:
        av = abs(v)
        if av <= 0.1:
            return "low"
        if av <= 0.2:
            return "moderate"
        return "high"
    return "unknown"


def generate_report(data: dict[str, Any], *, title: str = "CFAudit Executive Summary") -> str:
    """Build markdown report from fairness endpoint payload."""
    metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
    protected_col = data.get("protected_col", "N/A") if isinstance(data, dict) else "N/A"
    n_rows = data.get("n_rows", "N/A") if isinstance(data, dict) else "N/A"
    group_summary = data.get("group_summary", {}) if isinstance(data, dict) else {}

    risks: list[str] = []
    for key, value in metrics.items():
        level = _risk_from_metric(key, value)
        if level != "unknown":
            risks.append(f"- `{key}`: `{value}` ({level} risk)")

    if not risks:
        risks = ["- No risk-gradable metrics were returned."]

    groups = ", ".join(sorted(group_summary.keys())) if isinstance(group_summary, dict) else "N/A"
    metric_lines = [f"- `{k}`: `{v}`" for k, v in metrics.items()] if metrics else ["- No metrics returned."]

    return "\n".join(
        [
            f"# {title}",
            "",
            "## Audit Scope",
            f"- Protected attribute: `{protected_col}`",
            f"- Evaluated rows: `{n_rows}`",
            f"- Observed groups: `{groups}`",
            "",
            "## Core Metrics",
            *metric_lines,
            "",
            "## Risk Interpretation",
            *risks,
            "",
            "## Recommendation",
            "- Investigate features and thresholds driving disparities with high-risk indicators before deployment.",
        ]
    )


def generate_pdf_report(
    data: dict[str, Any],
    *,
    session_identifier: str,
    compliance_status: str,
    title: str = "CFAudit Executive Summary",
) -> bytes:
    """Create branded PDF artifact for audit trail packaging."""
    if not _HAS_FPDF:
        fallback_text = generate_report(data, title=title)
        return fallback_text.encode("utf-8")

    metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
    protected_col = data.get("protected_col", "N/A") if isinstance(data, dict) else "N/A"
    n_rows = data.get("n_rows", "N/A") if isinstance(data, dict) else "N/A"
    group_summary = data.get("group_summary", {}) if isinstance(data, dict) else {}

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    groups = ", ".join(sorted(group_summary.keys())) if isinstance(group_summary, dict) else "N/A"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.set_fill_color(17, 24, 39)
    pdf.rect(0, 0, 210, 30, style="F")
    pdf.set_text_color(241, 245, 249)
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_xy(12, 9)
    pdf.cell(0, 10, txt=title)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_xy(12, 36)
    pdf.multi_cell(0, 7, txt="Industrial Audit Artifact", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 8, txt="Audit Scope", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 7, txt=f"Protected Attribute: {protected_col}", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 7, txt=f"Evaluated Rows: {n_rows}", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 7, txt=f"Observed Groups: {groups or 'N/A'}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 8, txt="Core Metrics", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    if not metrics:
        pdf.multi_cell(0, 6, txt="- No metrics returned.", new_x="LMARGIN", new_y="NEXT")
    else:
        for key, value in metrics.items():
            pdf.multi_cell(0, 6, txt=f"- {key}: {value}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 8, txt="Risk Interpretation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    if not metrics:
        pdf.multi_cell(0, 6, txt="- No risk-gradable metrics returned.", new_x="LMARGIN", new_y="NEXT")
    else:
        for key, value in metrics.items():
            level = _risk_from_metric(key, value)
            if level != "unknown":
                pdf.multi_cell(0, 6, txt=f"- {key}: {value} ({level} risk)", new_x="LMARGIN", new_y="NEXT")

    # Compliance seal at the page bottom for screenshot-verifiable artifacts.
    pdf.set_y(-32)
    pdf.set_draw_color(30, 41, 59)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.set_y(pdf.get_y() + 3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.multi_cell(0, 6, txt="Compliance Seal", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5,
        txt=(
            f"Timestamp: {now_utc} | Session Identifier: {session_identifier} | "
            f"Compliance Status: {compliance_status}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    raw = pdf.output(dest="S")
    if isinstance(raw, str):
        return raw.encode("latin-1")
    return bytes(raw)
