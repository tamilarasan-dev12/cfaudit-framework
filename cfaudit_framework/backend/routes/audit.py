"""Backend audit routes scaffold."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

router = APIRouter(prefix="/audit")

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
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {e}")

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
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / (model_file.filename or "model.joblib")
        p.write_bytes(model_bytes)

        from cfaudit_framework.models.model_loader import load_model

        model = load_model(str(p))

    X = df[cols]

    if not hasattr(model, "predict"):
        raise HTTPException(status_code=400, detail="Loaded model does not implement predict")

    try:
        y_pred = model.predict(X)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Model prediction failed: {e}")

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

    metrics = {}
    if y_true is not None:
        try:
            metrics["accuracy"] = float((out["y_pred"] == y_true).mean())
        except Exception:
            pass

    preview = out.head(50).to_dict(orient="records")
    return {
        "n_rows": int(out.shape[0]),
        "columns": list(out.columns),
        "metrics": metrics,
        "preview": preview,
    }
