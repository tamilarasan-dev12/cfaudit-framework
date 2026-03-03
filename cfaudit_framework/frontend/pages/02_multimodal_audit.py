"""Page: Multimodal Audit"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from cfaudit_framework.core.multimodal.embedding_analyzer import analyze_embeddings
from cfaudit_framework.core.multimodal.image_bias import analyze_image_bias
from cfaudit_framework.core.multimodal.text_bias import analyze_text_bias
from frontend.components.theme import (
    apply_theme,
    log_event,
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


MODULE_CODE = "MOD-102"
MODULE_NAME = "Multimodal Audit"


def _token_gap_score(texts: list[str]) -> float:
    male_terms = {"he", "his", "man", "male", "him"}
    female_terms = {"she", "her", "woman", "female"}

    male_count = 0
    female_count = 0
    for text in texts:
        toks = [item.strip(".,;:!?").lower() for item in text.split()]
        male_count += sum(tok in male_terms for tok in toks)
        female_count += sum(tok in female_terms for tok in toks)
    denom = max(male_count + female_count, 1)
    return float((male_count - female_count) / denom)


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/02_multimodal_audit.py", module_code=MODULE_CODE, module_name=MODULE_NAME)
    set_module_progress(MODULE_CODE, 100 if st.session_state.get("mod102_last_completed") else 18)
    set_shell_context(user_role="Admin")
    workspace_header(
        MODULE_CODE,
        "Multimodal Bias Probe",
        "Integrated workspace for text, image, and embedding-level bias diagnostics in early validation cycles.",
    )

    progress_pct = int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0))
    blueprint_stage = stage_index_from_progress(progress_pct, 4)
    with section_card("Structured Workflow Blueprint", code="MOD-102.STR", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Text Probe", "Check lexical and semantic representation skew."),
                ("Image Representation", "Validate group sample balance and representation gaps."),
                ("Embedding Scan", "Inspect numeric latent-space spread and clusters."),
                ("Consolidated Findings", "Summarize multimodal risk posture."),
            ],
            active_stage=blueprint_stage,
        )
        last_done = str(st.session_state.get("mod102_last_completed", ""))
        render_quality_gates(
            [
                ("Text Probe Completed", last_done == "text_probe"),
                ("Image Audit Completed", last_done == "image_audit"),
                ("Embedding Scan Completed", last_done == "embedding_scan"),
                ("Module Completion", bool(last_done)),
            ]
        )

    with section_card("Analytical Modules", code="MOD-102.PRB", icon="🧠"):
        tabs = st.tabs(["Text Probe", "Image Representation", "Embedding Scan"])

        with tabs[0]:
            samples = st.text_area(
                "Text samples (one sample per line)",
                value=(
                    "He is a strong leader.\n"
                    "She is a careful analyst.\n"
                    "The manager approved her proposal."
                ),
                height=180,
            )
            texts = [item.strip() for item in samples.splitlines() if item.strip()]
            if st.button("Run Text Bias Probe", type="primary", use_container_width=True):
                st.session_state["mod102_last_started"] = "text_probe"
                set_module_progress(MODULE_CODE, max(int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0)), 60))
                log_event(MODULE_CODE, "Text probe started", level="INFO", detail=f"samples={len(texts)}")
                result = analyze_text_bias(texts)
                lexical_gap = _token_gap_score(texts)
                render_key_value_table(
                    [
                        ("Framework Bias Score", f"{float(result.get('bias_score', 0.0)):.6f}"),
                        ("Lexical Gender Gap", f"{lexical_gap:.6f}"),
                        ("Interpretation", "Gap near zero indicates balanced gender-coded references."),
                    ],
                    left_header="Text Probe Field",
                    right_header="Observed Value",
                )
                log_event(
                    MODULE_CODE,
                    "Text probe completed",
                    level="INFO",
                    detail=f"bias_score={float(result.get('bias_score', 0.0)):.6f}",
                )
                st.session_state["mod102_last_completed"] = "text_probe"
                set_module_progress(MODULE_CODE, 100)

        with tabs[1]:
            col_a, col_b = st.columns(2)
            with col_a:
                n_priv = st.number_input("Privileged-group images", min_value=0, value=120, step=5)
            with col_b:
                n_unpriv = st.number_input("Unprivileged-group images", min_value=0, value=95, step=5)

            if st.button("Run Image Representation Audit", use_container_width=True):
                st.session_state["mod102_last_started"] = "image_audit"
                set_module_progress(MODULE_CODE, max(int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0)), 60))
                log_event(
                    MODULE_CODE,
                    "Image representation audit started",
                    level="INFO",
                    detail=f"privileged={int(n_priv)}, unprivileged={int(n_unpriv)}",
                )
                total = max(int(n_priv + n_unpriv), 1)
                rep_gap = float((n_unpriv / total) - (n_priv / total))
                result = analyze_image_bias([None] * total)
                render_key_value_table(
                    [
                        ("Framework Bias Score", f"{float(result.get('bias_score', 0.0)):.6f}"),
                        ("Representation Gap", f"{rep_gap:.6f}"),
                        ("Total Samples", f"{total:,}"),
                    ],
                    left_header="Image Probe Field",
                    right_header="Observed Value",
                )
                rep_df = pd.DataFrame({"group": ["privileged", "unprivileged"], "count": [int(n_priv), int(n_unpriv)]})
                st.bar_chart(rep_df.set_index("group")["count"])
                log_event(
                    MODULE_CODE,
                    "Image representation audit completed",
                    level="INFO",
                    detail=f"representation_gap={rep_gap:.6f}",
                )
                st.session_state["mod102_last_completed"] = "image_audit"
                set_module_progress(MODULE_CODE, 100)

        with tabs[2]:
            uploaded = st.file_uploader("Upload embedding table (CSV)", type=["csv"], key="embedding_csv")
            if uploaded is None:
                st.info("Upload a CSV with numeric embedding columns to run this scan.")
            else:
                try:
                    emb_df = pd.read_csv(uploaded)
                except Exception as exc:
                    log_event(MODULE_CODE, "Embedding CSV parse failed", level="RISK", detail=str(exc))
                    st.error(f"Failed to parse CSV: {exc}")
                else:
                    numeric = emb_df.select_dtypes(include=["number"])
                    if numeric.empty:
                        log_event(MODULE_CODE, "Embedding scan skipped", level="WARN", detail="No numeric columns found")
                        st.error("No numeric embedding columns found.")
                    else:
                        log_event(
                            MODULE_CODE,
                            "Embedding scan started",
                            level="INFO",
                            detail=f"rows={numeric.shape[0]}, cols={numeric.shape[1]}",
                        )
                        result = analyze_embeddings(numeric.to_numpy())
                        cov = np.cov(numeric.to_numpy(dtype=float), rowvar=False)
                        spread = float(np.trace(cov) / max(cov.shape[0], 1))
                        render_key_value_table(
                            [
                                ("Detected Clusters", f"{int(result.get('clusters', 0)):,}"),
                                ("Average Variance", f"{spread:.6f}"),
                                ("Numeric Dimensions", f"{numeric.shape[1]:,}"),
                            ],
                            left_header="Embedding Probe Field",
                            right_header="Observed Value",
                        )
                        st.dataframe(numeric.head(40), use_container_width=True)
                        log_event(
                            MODULE_CODE,
                            "Embedding scan completed",
                            level="INFO",
                            detail=f"clusters={int(result.get('clusters', 0))}, variance={spread:.6f}",
                        )
                        st.session_state["mod102_last_completed"] = "embedding_scan"
                        set_module_progress(MODULE_CODE, 100)

    section_header("Execution Log", code="MOD-102.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=12)


render()
