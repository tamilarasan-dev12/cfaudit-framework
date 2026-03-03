"""Page: Causal Analysis"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from cfaudit_framework.core.causal_engine.causal_graph_builder import build_causal_graph
from cfaudit_framework.core.causal_engine.counterfactual_analysis import generate_counterfactuals
from cfaudit_framework.core.causal_engine.do_calculus import estimate_causal_effect
from frontend.components.data_preview import render_data_preview
from frontend.components.metrics_display import dataset_profile
from frontend.components.theme import (
    apply_theme,
    get_plotly_theme,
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

try:
    import plotly.graph_objects as go

    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

try:
    from streamlit_agraph import Config, Edge, Node, agraph

    _HAS_AGRAPH = True
except Exception:
    _HAS_AGRAPH = False


MODULE_CODE = "MOD-103"
MODULE_NAME = "Causal Analysis"


def _edge_frame(graph: dict[str, object]) -> pd.DataFrame:
    edges = graph.get("edges", []) if isinstance(graph, dict) else []
    if not isinstance(edges, list):
        return pd.DataFrame(columns=["source", "target", "weight"])
    frame = pd.DataFrame(edges)
    for col in ["source", "target", "weight"]:
        if col not in frame.columns:
            frame[col] = None
    return frame[["source", "target", "weight"]]


def _render_interactive_graph(graph: dict[str, object]) -> None:
    if not _HAS_AGRAPH:
        st.info("Install `streamlit-agraph` for draggable causal nodes.")
        return
    nodes_raw = graph.get("nodes", []) if isinstance(graph, dict) else []
    edges_raw = graph.get("edges", []) if isinstance(graph, dict) else []
    nodes = [Node(id=str(node), label=str(node), size=18) for node in nodes_raw]
    edges = []
    for edge in edges_raw:
        if not isinstance(edge, dict):
            continue
        source = edge.get("source")
        target = edge.get("target")
        if source is None or target is None:
            continue
        weight = edge.get("weight")
        label = f"{float(weight):.2f}" if isinstance(weight, (int, float)) else ""
        edges.append(Edge(source=str(source), target=str(target), label=label))

    config = Config(
        width=920,
        height=430,
        directed=True,
        physics=True,
        hierarchical=False,
        nodeHighlightBehavior=True,
        highlightColor="#3B82F6",
        collapsible=False,
    )
    selected_node = agraph(nodes=nodes, edges=edges, config=config)
    if selected_node:
        st.caption(f"Selected node: `{selected_node}`")


def _render_sankey(graph: dict[str, object], *, treatment: str, outcome: str) -> None:
    edges_df = _edge_frame(graph)
    if edges_df.empty:
        st.info("Generate or edit graph edges to render Sankey flow.")
        return
    edges_df = edges_df.dropna(subset=["source", "target"])
    if edges_df.empty:
        st.info("Graph edges are missing source/target values.")
        return

    nodes = sorted(set(edges_df["source"].astype(str)).union(set(edges_df["target"].astype(str))))
    if len(nodes) < 2:
        st.info("Need at least two nodes for Sankey rendering.")
        return
    node_map = {name: idx for idx, name in enumerate(nodes)}

    if "weight" in edges_df.columns:
        numeric_weight = pd.to_numeric(edges_df["weight"], errors="coerce")
    else:
        numeric_weight = pd.Series([1.0] * len(edges_df))
    values = numeric_weight.fillna(1.0).abs().clip(lower=0.01).tolist()
    sources = [node_map[str(src)] for src in edges_df["source"]]
    targets = [node_map[str(dst)] for dst in edges_df["target"]]

    if _HAS_PLOTLY:
        theme = get_plotly_theme()
        node_colors = []
        for name in nodes:
            if name == treatment:
                node_colors.append("#2563EB")
            elif name == outcome:
                node_colors.append("#16A34A")
            else:
                node_colors.append("#94A3B8")

        fig = go.Figure(
            data=[
                go.Sankey(
                    arrangement="snap",
                    node={
                        "pad": 18,
                        "thickness": 18,
                        "label": nodes,
                        "color": node_colors,
                    },
                    link={
                        "source": sources,
                        "target": targets,
                        "value": values,
                        "color": "rgba(59,130,246,0.35)",
                    },
                )
            ]
        )
        fig.update_layout(
            title=f"Causal Flow: {treatment} → {outcome}",
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 16, "r": 16, "t": 48, "b": 10},
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        return

    st.dataframe(edges_df, use_container_width=True, hide_index=True)


def render() -> None:
    apply_theme()
    render_sidebar(active_path="pages/03_causal_analysis.py", module_code=MODULE_CODE, module_name=MODULE_NAME)
    set_module_progress(MODULE_CODE, 18 if not st.session_state.get("mod103_graph") else 66)
    set_shell_context(user_role="Admin")
    workspace_header(
        MODULE_CODE,
        "Causal Analysis Workspace",
        "Correlation-informed graph building, treatment-effect estimation, and counterfactual scenario generation.",
    )

    progress_pct = int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0))
    blueprint_stage = stage_index_from_progress(progress_pct, 5)
    with section_card("Structured Workflow Blueprint", code="MOD-103.STR", icon="🧱"):
        render_workflow_blueprint(
            [
                ("Dataset Intake", "Load treatment-outcome tabular evidence."),
                ("Graph Construction", "Build and optionally edit causal relationships."),
                ("Intervention Analysis", "Estimate treatment effect with defined variables."),
                ("Flow Interpretation", "Trace causal channels via Sankey visualization."),
                ("Counterfactual Probe", "Generate what-if protected-feature alternatives."),
            ],
            active_stage=blueprint_stage,
        )
        render_quality_gates(
            [
                ("Dataset Loaded", bool(st.session_state.get("mod103_dataset_signature"))),
                ("Graph Generated", bool(st.session_state.get("mod103_graph"))),
                ("Effect Estimated", bool(st.session_state.get("mod103_effect_estimated"))),
                ("Counterfactual Produced", bool(st.session_state.get("mod103_counterfactual_done"))),
            ]
        )

    with section_card("Dataset Intake", code="MOD-103.INP", icon="📥"):
        uploaded = st.file_uploader("Upload causal analysis dataset (CSV)", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV with treatment and outcome columns to begin.")
        section_header("Execution Log", code="MOD-103.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=10)
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        log_event(MODULE_CODE, "Dataset parse failed", level="RISK", detail=str(exc))
        st.error(f"Failed to parse CSV: {exc}")
        section_header("Execution Log", code="MOD-103.LOG")
        render_execution_log(module_code=MODULE_CODE, limit=10)
        return

    dataset_signature = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("mod103_dataset_signature") != dataset_signature:
        log_event(
            MODULE_CODE,
            "Dataset loaded",
            level="INFO",
            detail=f"rows={df.shape[0]}, cols={df.shape[1]}",
        )
        st.session_state["mod103_dataset_signature"] = dataset_signature
        st.session_state.pop("mod103_graph", None)
        st.session_state.pop("mod103_threshold", None)

    with section_card("Dataset Review", code="MOD-103.DAT", icon="🧾"):
        dataset_profile(df)
        set_module_progress(MODULE_CODE, max(int(st.session_state.get("cf_module_progress", {}).get(MODULE_CODE, 0)), 42))
        render_data_preview(df, key_prefix="mod103_data_preview", preview_rows=1200)

    with section_card("Causal Methods", code="MOD-103.CAU", icon="🔍"):
        tabs = st.tabs(["Graph Builder", "Treatment Effect", "Counterfactual Probe"])

        with tabs[0]:
            threshold = st.slider(
                "Edge correlation threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.30,
                step=0.05,
            )
            if st.button("Build Causal Graph", type="primary", use_container_width=True):
                graph = build_causal_graph(df, corr_threshold=float(threshold))
                st.session_state["mod103_graph"] = graph
                st.session_state["mod103_threshold"] = float(threshold)
                edges = graph.get("edges", [])
                set_module_progress(MODULE_CODE, 66)
                log_event(
                    MODULE_CODE,
                    "Causal graph generated",
                    level="INFO",
                    detail=f"threshold={float(threshold):.2f}, edges={len(edges)}",
                )

            graph = st.session_state.get("mod103_graph")
            threshold_used = st.session_state.get("mod103_threshold", float(threshold))
            if not graph:
                st.info("Set a threshold and run graph generation.")
            else:
                edges = graph.get("edges", [])
                render_key_value_table(
                    [
                        ("Graph Nodes", f"{len(graph.get('nodes', [])):,}"),
                        ("Graph Edges", f"{len(edges):,}"),
                        ("Threshold", f"{float(threshold_used):.2f}"),
                    ],
                    left_header="Graph Field",
                    right_header="Observed Value",
                )
                st.caption("Interactive graph canvas (drag nodes to rearrange view).")
                _render_interactive_graph(graph if isinstance(graph, dict) else {})
                edge_df = _edge_frame(graph if isinstance(graph, dict) else {})
                edited_edges = st.data_editor(
                    edge_df,
                    num_rows="dynamic",
                    use_container_width=True,
                    key="mod103_edge_editor",
                )
                if st.button("Apply Edited Graph", use_container_width=True):
                    cleaned_edges: list[dict[str, object]] = []
                    for row in edited_edges.to_dict("records"):
                        src = str(row.get("source", "")).strip()
                        dst = str(row.get("target", "")).strip()
                        if not src or not dst:
                            continue
                        weight_raw = row.get("weight", 1.0)
                        try:
                            weight = float(weight_raw)
                        except Exception:
                            weight = 1.0
                        cleaned_edges.append({"source": src, "target": dst, "weight": weight})

                    existing_nodes = [str(node) for node in graph.get("nodes", [])] if isinstance(graph, dict) else []
                    edited_nodes = sorted(set(existing_nodes + [e["source"] for e in cleaned_edges] + [e["target"] for e in cleaned_edges]))
                    st.session_state["mod103_graph"] = {"nodes": edited_nodes, "edges": cleaned_edges}
                    graph = st.session_state["mod103_graph"]
                    st.success("Graph relationships updated from edited edge table.")
                    log_event(MODULE_CODE, "Graph relationships updated", level="INFO", detail=f"edges={len(cleaned_edges)}")

        with tabs[1]:
            cols = list(df.columns)
            treatment = st.selectbox("Treatment variable", options=cols, index=0)
            outcome = st.selectbox("Outcome variable", options=cols, index=min(1, len(cols) - 1))
            if st.button("Estimate Causal Effect", type="primary", use_container_width=True):
                effect = estimate_causal_effect(df, treatment=treatment, outcome=outcome)
                render_key_value_table(
                    [
                        ("Treatment Variable", treatment),
                        ("Outcome Variable", outcome),
                        ("Estimated Effect (high vs low treatment)", f"{float(effect):.6f}"),
                        ("Method Note", "Proxy estimate, not a full identification strategy."),
                    ],
                    left_header="Effect Field",
                    right_header="Observed Value",
                )
                st.session_state["mod103_effect_estimated"] = True
                set_module_progress(MODULE_CODE, 100)
                log_event(
                    MODULE_CODE,
                    "Treatment effect estimated",
                    level="INFO",
                    detail=f"treatment={treatment}, outcome={outcome}, effect={float(effect):.6f}",
                )

            st.caption("Sankey causal flow from treatment to outcome")
            flow_graph = st.session_state.get("mod103_graph")
            if not flow_graph:
                flow_graph = build_causal_graph(df, corr_threshold=float(st.session_state.get("mod103_threshold", 0.30)))
            _render_sankey(flow_graph if isinstance(flow_graph, dict) else {}, treatment=treatment, outcome=outcome)

        with tabs[2]:
            if df.empty:
                st.info("Dataset has no rows.")
            else:
                row_idx = st.number_input(
                    "Instance index",
                    min_value=0,
                    max_value=max(len(df) - 1, 0),
                    value=0,
                    step=1,
                )
                protected_key = st.selectbox("Protected feature", options=list(df.columns), index=0)
                instance = df.iloc[int(row_idx)].to_dict()
                st.json(instance)
                if st.button("Generate Counterfactual", use_container_width=True):
                    cfs = generate_counterfactuals(instance, protected_key=protected_key)
                    if cfs:
                        st.success("Counterfactual generated.")
                        st.json(cfs[0])
                        st.session_state["mod103_counterfactual_done"] = True
                        set_module_progress(MODULE_CODE, 100)
                        log_event(
                            MODULE_CODE,
                            "Counterfactual generated",
                            level="INFO",
                            detail=f"row={int(row_idx)}, protected_key={protected_key}",
                        )
                    else:
                        st.warning("No counterfactual generated for the selected feature/value.")
                        log_event(
                            MODULE_CODE,
                            "Counterfactual generation returned empty",
                            level="WARN",
                            detail=f"row={int(row_idx)}, protected_key={protected_key}",
                        )

    section_header("Execution Log", code="MOD-103.LOG")
    render_execution_log(module_code=MODULE_CODE, limit=12)


render()
