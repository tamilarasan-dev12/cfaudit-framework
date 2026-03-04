"""Shared state and helper utilities for the linear workflow UI."""
from __future__ import annotations

import io
import json
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st


STEP_TITLES: dict[int, str] = {
    1: "Upload Assets",
    2: "Configure Audit",
    3: "Running Audit",
    4: "Results Dashboard",
    5: "Mitigation",
    6: "Report",
}

RISK_COLORS: dict[str, str] = {
    "HIGH": "#DC2626",
    "MODERATE": "#F59E0B",
    "LOW": "#16A34A",
    "INFO": "#2563EB",
}

METRIC_OPTIONS: list[str] = [
    "statistical_parity_difference",
    "disparate_impact",
    "equal_opportunity_difference",
    "calibration_bias_difference",
    "tpr_gap",
    "fpr_gap",
]


def init_workflow_state() -> None:
    """Initialize workflow session state keys."""
    defaults: dict[str, Any] = {
        "wf_started": False,
        "wf_step": 1,
        "wf_backend_url": "http://localhost:8000",
        "wf_api_key": "",
        "wf_model_bytes": None,
        "wf_model_name": None,
        "wf_dataset_df": None,
        "wf_dataset_bytes": None,
        "wf_dataset_name": None,
        "wf_target_col": None,
        "wf_protected_attrs": [],
        "wf_config": None,
        "wf_run_state": "idle",
        "wf_run_error": None,
        "wf_run_result": None,
        "wf_mitigation_payload": None,
        "wf_mitigation_summary": None,
        "wf_session_id": str(uuid4()).split("-")[0].upper(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_workflow_state() -> None:
    """Reset workflow values and return user to the landing screen."""
    keep = {"wf_backend_url", "wf_api_key"}
    for key in list(st.session_state.keys()):
        if key.startswith("wf_") and key not in keep:
            del st.session_state[key]
    init_workflow_state()
    st.session_state["wf_started"] = False
    st.session_state["wf_step"] = 1


def go_to_step(step: int) -> None:
    """Navigate to a workflow step."""
    st.session_state["wf_step"] = max(1, min(6, int(step)))
    st.rerun()


def infer_prediction_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Infer likely prediction and probability columns from names."""
    pred_tokens = ("y_pred", "pred", "prediction", "output")
    prob_tokens = ("y_prob", "prob", "score", "confidence")

    pred_col = next((c for c in df.columns if any(tok in c.lower() for tok in pred_tokens)), None)
    prob_col = next((c for c in df.columns if any(tok in c.lower() for tok in prob_tokens)), None)
    return pred_col, prob_col


def _load_model_from_bytes(model_bytes: bytes):
    try:
        import joblib  # lazy import
    except Exception as exc:  # pragma: no cover - dependency fallback
        raise RuntimeError(f"Model loading dependency missing: {exc}")

    try:
        return joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise RuntimeError(f"Unable to load model artifact: {exc}")


def add_model_predictions(
    df: pd.DataFrame,
    *,
    model_bytes: bytes | None,
    target_col: str | None,
    protected_attrs: list[str],
    threshold: float,
) -> tuple[pd.DataFrame, str | None, str | None, str]:
    """Ensure dataframe has prediction columns, using uploaded model when needed."""
    out = df.copy()
    pred_col, prob_col = infer_prediction_columns(out)
    if pred_col or prob_col:
        return out, pred_col, prob_col, "Prediction columns detected from uploaded dataset."

    if not model_bytes:
        raise RuntimeError(
            "No prediction columns found. Upload a compatible model or include prediction/probability columns in the dataset."
        )

    model = _load_model_from_bytes(model_bytes)
    excluded = {target_col, *protected_attrs, pred_col, prob_col}
    feature_cols = [c for c in out.columns if c not in excluded]
    if not feature_cols:
        raise RuntimeError("Unable to infer feature columns for model prediction.")

    X = out[feature_cols]
    if not hasattr(model, "predict"):
        raise RuntimeError("Uploaded model does not implement predict().")

    try:
        out["y_pred"] = model.predict(X)
    except Exception as exc:
        raise RuntimeError(f"Model prediction failed: {exc}")

    pred_col = "y_pred"
    prob_col = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            if hasattr(proba, "shape") and len(proba.shape) == 2 and proba.shape[1] >= 2:
                out["y_prob"] = proba[:, 1]
                prob_col = "y_prob"
        except Exception:
            prob_col = None

    if prob_col is None:
        out["y_prob"] = (pd.to_numeric(out["y_pred"], errors="coerce") >= float(threshold)).astype(float)
        prob_col = "y_prob"

    return out, pred_col, prob_col, "Predictions generated from uploaded model."


def choose_group_values(df: pd.DataFrame, protected_col: str) -> tuple[str, str]:
    """Select privileged and unprivileged groups from observed frequencies."""
    values = df[protected_col].astype(str).dropna()
    counts = values.value_counts(dropna=False)
    if counts.shape[0] < 2:
        raise RuntimeError(f"Protected attribute `{protected_col}` must contain at least two groups.")
    return str(counts.index[0]), str(counts.index[1])


def detect_positive_label(series: pd.Series) -> str:
    """Pick a reasonable positive label based on observed prediction values."""
    if pd.api.types.is_bool_dtype(series):
        return "True"
    numeric = pd.to_numeric(series, errors="coerce")
    if not numeric.isna().all():
        uniq = sorted(set(float(v) for v in numeric.dropna().tolist()))
        if 1.0 in uniq:
            return "1"
        if uniq:
            return str(int(uniq[-1])) if float(uniq[-1]).is_integer() else str(uniq[-1])
    uniq_txt = sorted(set(series.astype(str).dropna().tolist()))
    if "1" in uniq_txt:
        return "1"
    if "yes" in [u.lower() for u in uniq_txt]:
        return "yes"
    return uniq_txt[-1] if uniq_txt else "1"


def compute_accuracy(df: pd.DataFrame, *, target_col: str | None, pred_col: str | None) -> float | None:
    """Compute accuracy when target and prediction columns are available."""
    if not target_col or not pred_col or target_col not in df.columns or pred_col not in df.columns:
        return None
    try:
        return float((df[target_col].astype(str) == df[pred_col].astype(str)).mean())
    except Exception:
        return None


def safe_float(value: Any, *, default: float = 0.0) -> float:
    """Parse a finite float from mixed input, falling back to default."""
    if isinstance(value, (int, float, np.floating)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else float(default)
    if isinstance(value, str):
        parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if not pd.isna(parsed):
            numeric = float(parsed)
            if np.isfinite(numeric):
                return numeric
    return float(default)


def safe_threshold(value: Any, *, default: float = 0.5) -> float:
    """Normalize threshold to a finite value within [0, 1]."""
    threshold = safe_float(value, default=default)
    if threshold < 0.0:
        return 0.0
    if threshold > 1.0:
        return 1.0
    return threshold


def compute_bias_severity(metrics: dict[str, Any]) -> int:
    """Compute a 0-100 bias severity index."""
    dpd = abs(safe_float(metrics.get("statistical_parity_difference"), default=0.0))
    eod = abs(safe_float(metrics.get("equal_opportunity_difference"), default=0.0))
    di = safe_float(metrics.get("disparate_impact"), default=1.0)
    di_penalty = min(abs(1.0 - di), 1.0)
    score = (0.45 * min(dpd, 1.0) + 0.35 * min(eod, 1.0) + 0.20 * di_penalty) * 100.0
    return int(max(0, min(100, round(score))))


def risk_level_from_bias_severity(bias_severity: int) -> str:
    if bias_severity > 50:
        return "HIGH"
    if bias_severity > 20:
        return "MODERATE"
    return "LOW"


def compute_ai_risk_score(bias_severity: int) -> float:
    """Convert 0-100 severity into a 0-10 risk score."""
    return round(float(bias_severity) / 10.0, 1)


def compute_drift_status(df: pd.DataFrame, *, enabled: bool) -> str:
    """Simple data-health proxy for drift status."""
    if not enabled:
        return "NOT ENABLED"
    missing_ratio = float(df.isna().sum().sum()) / max(float(df.shape[0] * df.shape[1]), 1.0)
    if missing_ratio > 0.2:
        return "HIGH"
    if missing_ratio > 0.08:
        return "MODERATE"
    return "LOW"


def humanize_metric_name(name: str) -> str:
    return name.replace("_", " ").strip().title()


def metric_status(name: str, value: Any) -> str:
    if not isinstance(value, (int, float, np.floating)):
        return "INFO"
    v = float(value)
    key = name.lower()
    if key == "disparate_impact":
        if 0.8 <= v <= 1.25:
            return "LOW"
        if 0.7 <= v <= 1.43:
            return "MODERATE"
        return "HIGH"
    if key in {"statistical_parity_difference", "equal_opportunity_difference", "tpr_gap", "fpr_gap"}:
        av = abs(v)
        if av <= 0.1:
            return "LOW"
        if av <= 0.2:
            return "MODERATE"
        return "HIGH"
    return "INFO"


def build_group_status_table(group_summary: dict[str, Any]) -> pd.DataFrame:
    """Build traffic-light table for group-level selection-rate gaps."""
    rows: list[dict[str, str]] = []
    rates: dict[str, float] = {}
    for group, data in group_summary.items():
        if isinstance(data, dict) and isinstance(data.get("selection_rate"), (int, float)):
            rates[str(group)] = float(data["selection_rate"])

    if not rates:
        return pd.DataFrame(columns=["Group", "Status"])

    best = max(rates.values())
    for group, rate in rates.items():
        gap = best - rate
        if gap > 0.2:
            icon = "🔴"
        elif gap > 0.1:
            icon = "🟡"
        else:
            icon = "🟢"
        rows.append({"Group": group, "Status": icon})
    return pd.DataFrame(rows)


def format_ratio(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.1%}"


def build_tradeoff_table(
    base_metrics: dict[str, Any],
    mitigated_metrics: dict[str, Any] | None,
) -> pd.DataFrame:
    """Build Original vs After Mitigation table."""
    mapping = [
        ("accuracy", "Accuracy"),
        ("statistical_parity_difference", "SPD"),
        ("disparate_impact", "Disparate Impact"),
        ("equal_opportunity_difference", "EOD"),
    ]
    rows: list[dict[str, str]] = []
    for key, label in mapping:
        before = base_metrics.get(key, "--")
        after = mitigated_metrics.get(key, "--") if isinstance(mitigated_metrics, dict) else "--"
        if isinstance(before, (int, float)):
            before_txt = f"{float(before):.4f}"
        else:
            before_txt = str(before)
        if isinstance(after, (int, float)):
            after_txt = f"{float(after):.4f}"
        else:
            after_txt = str(after)
        rows.append({"Metric": label, "Original": before_txt, "After Mitigation": after_txt})
    return pd.DataFrame(rows)


def to_pretty_json(data: dict[str, Any]) -> bytes:
    return json.dumps(data, indent=2, default=str).encode("utf-8")
