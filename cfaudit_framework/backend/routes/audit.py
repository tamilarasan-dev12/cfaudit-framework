"""Backend audit routes."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from cfaudit_framework.core.causal_engine.causal_graph_builder import build_causal_graph
from cfaudit_framework.core.causal_engine.counterfactual_analysis import generate_counterfactuals
from cfaudit_framework.core.causal_engine.do_calculus import estimate_causal_effect

router = APIRouter(prefix="/audit")


def _to_json_safe(value: Any):
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not np.isfinite(f):
            return None
        return f
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_to_json_safe(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {k: _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    return value


def _default_treatment_outcome(df: pd.DataFrame, treatment: str | None, outcome: str | None) -> tuple[str | None, str | None]:
    t = treatment if treatment in df.columns else None
    o = outcome if outcome in df.columns else None
    if t and o:
        return t, o

    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    if len(numeric_cols) >= 2:
        return numeric_cols[0], numeric_cols[1]
    if len(df.columns) >= 2:
        return str(df.columns[0]), str(df.columns[1])
    return None, None


@router.post("/run")
def run_audit(model_name: str = "default"):
    return {"status": "audit_started", "model": model_name}


@router.post("/infer")
async def infer(
    model_file: UploadFile = File(...),
    dataset: UploadFile = File(...),
    feature_cols: str = Form(...),
    label_col: str | None = Form(None),
):
    if not dataset.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV datasets are supported")

    raw = await dataset.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {exc}")

    cols = [c.strip() for c in feature_cols.split(",") if c.strip()]
    if not cols:
        raise HTTPException(status_code=400, detail="feature_cols must not be empty")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing feature columns: {missing}")

    y_true = None
    if label_col:
        if label_col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Missing label_col: {label_col}")
        y_true = df[label_col]

    model_bytes = await model_file.read()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / (model_file.filename or "model.joblib")
        path.write_bytes(model_bytes)

        from cfaudit_framework.models.model_loader import load_model

        model = load_model(str(path))

    X = df[cols]
    if not hasattr(model, "predict"):
        raise HTTPException(status_code=400, detail="Loaded model does not implement predict")

    try:
        y_pred = model.predict(X)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Model prediction failed: {exc}")

    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            if hasattr(proba, "shape") and len(getattr(proba, "shape")) == 2 and proba.shape[1] >= 2:
                y_prob = proba[:, 1]
        except Exception:
            y_prob = None

    out = df.copy()
    out["y_pred"] = y_pred
    if y_prob is not None:
        out["y_prob"] = y_prob

    metrics: dict[str, float] = {}
    if y_true is not None:
        try:
            metrics["accuracy"] = float((out["y_pred"] == y_true).mean())
        except Exception:
            pass

    preview = out.head(50).to_dict(orient="records")
    return {
        "n_rows": int(out.shape[0]),
        "columns": list(out.columns),
        "metrics": _to_json_safe(metrics),
        "preview": _to_json_safe(preview),
    }


@router.post("/deep-analysis")
async def deep_analysis(
    dataset: UploadFile = File(...),
    protected_col: str | None = Form(None),
    treatment_col: str | None = Form(None),
    outcome_col: str | None = Form(None),
    counterfactual_index: int = Form(0),
    corr_threshold: float = Form(0.3),
):
    if not dataset.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are supported")

    raw = await dataset.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {exc}")

    graph = build_causal_graph(df, corr_threshold=float(corr_threshold))
    treatment, outcome = _default_treatment_outcome(df, treatment_col, outcome_col)
    effect = 0.0
    if treatment and outcome:
        effect = float(estimate_causal_effect(df, treatment=treatment, outcome=outcome))

    counterfactuals: list[dict[str, Any]] = []
    if protected_col and protected_col in df.columns and not df.empty:
        row_idx = int(np.clip(counterfactual_index, 0, len(df) - 1))
        instance = df.iloc[row_idx].to_dict()
        counterfactuals = generate_counterfactuals(instance, protected_key=protected_col)

    explainability: dict[str, Any] = {
        "status": "model_not_provided",
        "feature_importance": [],
        "shap": {"status": "not_available"},
        "lime": {"status": "not_available"},
    }

    # Lightweight proxy feature ranking when numeric data exists.
    numeric = df.select_dtypes(include=["number"])
    if not numeric.empty:
        variances = numeric.var(numeric_only=True).sort_values(ascending=False)
        explainability["feature_importance"] = [
            {"feature": str(col), "importance": float(val)}
            for col, val in variances.head(20).items()
        ]
        explainability["status"] = "proxy_from_variance"

    distribution = {
        "numeric_summary": numeric.describe().to_dict() if not numeric.empty else {},
        "categorical_top_counts": {
            str(col): df[col].astype(str).value_counts(dropna=False).head(10).to_dict()
            for col in df.columns
            if col not in numeric.columns
        },
    }

    return {
        "status": "completed",
        "n_rows": int(df.shape[0]),
        "columns": list(df.columns),
        "causal_analysis": {
            "graph": _to_json_safe(graph),
            "treatment": treatment,
            "outcome": outcome,
            "estimated_effect": effect,
            "counterfactuals": _to_json_safe(counterfactuals),
        },
        "explainability": _to_json_safe(explainability),
        "data_distribution": _to_json_safe(distribution),
    }
