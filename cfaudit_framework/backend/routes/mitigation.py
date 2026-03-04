"""Backend mitigation routes."""
from __future__ import annotations

from typing import Any

import io

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from cfaudit_framework.core.bias_detection.calibration_bias import calibration_bias_difference
from cfaudit_framework.core.bias_detection.disparate_impact import disparate_impact
from cfaudit_framework.core.bias_detection.equal_opportunity import equal_opportunity_difference
from cfaudit_framework.core.bias_detection.statistical_parity import statistical_parity_difference

router = APIRouter(prefix="/mitigation")


def _normalize_positive_label(positive_label: str, *references: pd.Series | None) -> Any:
    for ref in references:
        if ref is None:
            continue
        if pd.api.types.is_bool_dtype(ref):
            normalized = positive_label.strip().lower()
            if normalized in {"1", "true", "t", "yes", "y"}:
                return True
            if normalized in {"0", "false", "f", "no", "n"}:
                return False
            continue
        if pd.api.types.is_numeric_dtype(ref):
            parsed = pd.to_numeric(pd.Series([positive_label]), errors="coerce").iloc[0]
            if pd.isna(parsed):
                continue
            if pd.api.types.is_integer_dtype(ref):
                return int(parsed)
            return float(parsed)
    return positive_label


def _safe_div(num: int | float, den: int | float) -> float:
    return float("nan") if float(den) == 0.0 else float(num / den)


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


def _group_summary(y_pred: np.ndarray, group: np.ndarray, *, y_true: np.ndarray | None, positive_label: Any) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for gv in sorted(set(group.tolist())):
        mask = group == gv
        if mask.sum() == 0:
            continue
        row: dict[str, float] = {
            "n": float(mask.sum()),
            "selection_rate": float(np.mean(y_pred[mask] == positive_label)),
        }
        if y_true is not None:
            yt = y_true[mask]
            yp = y_pred[mask]
            tp = int(np.sum((yt == positive_label) & (yp == positive_label)))
            tn = int(np.sum((yt != positive_label) & (yp != positive_label)))
            fp = int(np.sum((yt != positive_label) & (yp == positive_label)))
            fn = int(np.sum((yt == positive_label) & (yp != positive_label)))
            row["tpr"] = _safe_div(tp, tp + fn)
            row["fpr"] = _safe_div(fp, fp + tn)
            row["precision"] = _safe_div(tp, tp + fp)
            row["recall"] = row["tpr"]
        out[str(gv)] = row
    return out


def _compute_metrics(
    *,
    y_pred: np.ndarray,
    group: np.ndarray,
    privileged_value: str,
    unprivileged_value: str,
    positive_label: Any,
    y_true: np.ndarray | None,
    y_prob: np.ndarray | None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    metrics: dict[str, float] = {
        "statistical_parity_difference": statistical_parity_difference(
            y_pred,
            group,
            privileged_value=privileged_value,
            unprivileged_value=unprivileged_value,
            positive_label=positive_label,
        ),
        "disparate_impact": disparate_impact(
            y_pred,
            group,
            privileged_value=privileged_value,
            unprivileged_value=unprivileged_value,
            positive_label=positive_label,
        ),
    }

    if y_true is not None:
        metrics["equal_opportunity_difference"] = equal_opportunity_difference(
            y_true,
            y_pred,
            group,
            privileged_value=privileged_value,
            unprivileged_value=unprivileged_value,
            positive_label=positive_label,
        )
        metrics["accuracy"] = float(np.mean(y_pred == y_true))

    if y_prob is not None:
        metrics["calibration_bias_difference"] = calibration_bias_difference(
            y_prob,
            group,
            privileged_value=privileged_value,
            unprivileged_value=unprivileged_value,
        )

    gs = _group_summary(y_pred, group, y_true=y_true, positive_label=positive_label)
    if y_true is not None:
        priv = str(privileged_value)
        unpriv = str(unprivileged_value)
        tpr_priv = float(gs.get(priv, {}).get("tpr", float("nan")))
        tpr_unpriv = float(gs.get(unpriv, {}).get("tpr", float("nan")))
        fpr_priv = float(gs.get(priv, {}).get("fpr", float("nan")))
        fpr_unpriv = float(gs.get(unpriv, {}).get("fpr", float("nan")))
        metrics["tpr_gap"] = tpr_unpriv - tpr_priv
        metrics["fpr_gap"] = fpr_unpriv - fpr_priv

    return metrics, gs


def _risk_label(metrics: dict[str, float]) -> str:
    spd = abs(float(metrics.get("statistical_parity_difference", 0.0)))
    eod = abs(float(metrics.get("equal_opportunity_difference", 0.0)))
    di = metrics.get("disparate_impact")
    if spd > 0.2 or eod > 0.2 or (isinstance(di, (int, float)) and (di < 0.8 or di > 1.25)):
        return "HIGH"
    if spd > 0.1 or eod > 0.1 or (isinstance(di, (int, float)) and (di < 0.9 or di > 1.1)):
        return "MODERATE"
    return "LOW"


def _objective(metrics: dict[str, float], *, baseline_accuracy: float | None = None) -> float:
    spd = abs(float(metrics.get("statistical_parity_difference", 0.0)))
    eod = abs(float(metrics.get("equal_opportunity_difference", 0.0)))
    di = metrics.get("disparate_impact")
    di_pen = 0.0
    if isinstance(di, (int, float)):
        di_pen = abs(float(di) - 1.0)

    acc_pen = 0.0
    if baseline_accuracy is not None and isinstance(metrics.get("accuracy"), (int, float)):
        current_acc = float(metrics["accuracy"])
        acc_pen = max(0.0, baseline_accuracy - current_acc)
    return spd + eod + 0.25 * di_pen + 0.35 * acc_pen


@router.post("/apply")
async def apply_mitigation(
    dataset: UploadFile = File(...),
    strategy: str = Form(...),
    protected_col: str = Form(...),
    privileged_value: str = Form(...),
    unprivileged_value: str = Form(...),
    label_col: str | None = Form(None),
    pred_col: str | None = Form(None),
    prob_col: str | None = Form(None),
    positive_label: str = Form("1"),
    threshold: float = Form(0.5),
):
    if not dataset.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are supported")

    raw = await dataset.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {exc}")

    if protected_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing protected_col: {protected_col}")
    if label_col and label_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing label_col: {label_col}")
    if pred_col and pred_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing pred_col: {pred_col}")
    if prob_col and prob_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing prob_col: {prob_col}")
    if not pred_col and not prob_col:
        raise HTTPException(status_code=400, detail="Provide at least one of pred_col or prob_col")

    group = df[protected_col].astype(str).to_numpy()
    y_true = df[label_col].to_numpy() if label_col else None

    y_pred_series = df[pred_col] if pred_col else None
    y_true_series = df[label_col] if label_col else None
    pos_label: Any = _normalize_positive_label(positive_label, y_pred_series, y_true_series)

    y_prob: np.ndarray | None = None
    if prob_col:
        y_prob = pd.to_numeric(df[prob_col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(y_prob).any():
            raise HTTPException(status_code=400, detail="prob_col contains non-numeric values")

    if pred_col:
        y_pred_base = df[pred_col].to_numpy()
    elif y_prob is not None:
        y_pred_base = (y_prob >= float(threshold)).astype(int)
        pos_label = 1
    else:
        raise HTTPException(status_code=400, detail="Unable to resolve baseline predictions")

    baseline_metrics, baseline_summary = _compute_metrics(
        y_pred=np.asarray(y_pred_base),
        group=group,
        privileged_value=str(privileged_value),
        unprivileged_value=str(unprivileged_value),
        positive_label=pos_label,
        y_true=y_true,
        y_prob=y_prob,
    )
    baseline_acc = float(baseline_metrics["accuracy"]) if isinstance(baseline_metrics.get("accuracy"), (int, float)) else None

    strategy_key = str(strategy).strip().lower()
    mitigation_details: dict[str, Any] = {}
    y_pred_mitigated = np.asarray(y_pred_base).copy()

    if strategy_key in {"reweight dataset", "reweight_dataset", "reweight"}:
        counts = pd.Series(group).value_counts(dropna=False)
        total = float(counts.sum())
        weights = {str(g): float(total / max(float(c), 1.0)) for g, c in counts.items()}
        mitigation_details["weights"] = weights
        mitigation_details["note"] = "Group reweighting computed; predictions unchanged without retraining."

    elif strategy_key in {"threshold adjustment", "threshold_adjustment"}:
        if y_prob is None:
            raise HTTPException(status_code=400, detail="Threshold adjustment requires prob_col.")
        best_obj = float("inf")
        best_threshold = float(threshold)
        best_pred = y_pred_mitigated
        for t in np.linspace(0.05, 0.95, 19):
            cand_pred = (y_prob >= float(t)).astype(int)
            cand_metrics, _ = _compute_metrics(
                y_pred=cand_pred,
                group=group,
                privileged_value=str(privileged_value),
                unprivileged_value=str(unprivileged_value),
                positive_label=1,
                y_true=y_true,
                y_prob=y_prob,
            )
            score = _objective(cand_metrics, baseline_accuracy=baseline_acc)
            if score < best_obj:
                best_obj = score
                best_threshold = float(t)
                best_pred = cand_pred
        y_pred_mitigated = best_pred
        pos_label = 1
        mitigation_details["threshold"] = best_threshold
        mitigation_details["objective"] = best_obj

    elif strategy_key in {"equalized odds", "equalized_odds"}:
        if y_prob is None or y_true is None:
            raise HTTPException(status_code=400, detail="Equalized odds requires both prob_col and label_col.")

        grid = np.linspace(0.1, 0.9, 17)
        best_obj = float("inf")
        best_priv = float(threshold)
        best_unpriv = float(threshold)
        best_pred = y_pred_mitigated
        priv_mask = group == str(privileged_value)
        unpriv_mask = group == str(unprivileged_value)

        for t_priv in grid:
            for t_unpriv in grid:
                cand_pred = np.asarray(y_pred_base).copy()
                cand_pred[priv_mask] = (y_prob[priv_mask] >= float(t_priv)).astype(int)
                cand_pred[unpriv_mask] = (y_prob[unpriv_mask] >= float(t_unpriv)).astype(int)
                cand_metrics, _ = _compute_metrics(
                    y_pred=cand_pred,
                    group=group,
                    privileged_value=str(privileged_value),
                    unprivileged_value=str(unprivileged_value),
                    positive_label=1,
                    y_true=y_true,
                    y_prob=y_prob,
                )
                tpr_gap = abs(float(cand_metrics.get("tpr_gap", 0.0)))
                fpr_gap = abs(float(cand_metrics.get("fpr_gap", 0.0)))
                score = tpr_gap + fpr_gap + 0.25 * _objective(cand_metrics, baseline_accuracy=baseline_acc)
                if score < best_obj:
                    best_obj = score
                    best_priv = float(t_priv)
                    best_unpriv = float(t_unpriv)
                    best_pred = cand_pred
        y_pred_mitigated = best_pred
        pos_label = 1
        mitigation_details["threshold_privileged"] = best_priv
        mitigation_details["threshold_unprivileged"] = best_unpriv
        mitigation_details["objective"] = best_obj

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported strategy: {strategy}. Use reweight dataset, threshold adjustment, or equalized odds.",
        )

    mitigated_metrics, mitigated_summary = _compute_metrics(
        y_pred=np.asarray(y_pred_mitigated),
        group=group,
        privileged_value=str(privileged_value),
        unprivileged_value=str(unprivileged_value),
        positive_label=pos_label,
        y_true=y_true,
        y_prob=y_prob,
    )

    delta: dict[str, float] = {}
    metric_keys = sorted(set(baseline_metrics.keys()).union(set(mitigated_metrics.keys())))
    for key in metric_keys:
        b = baseline_metrics.get(key)
        m = mitigated_metrics.get(key)
        if isinstance(b, (int, float)) and isinstance(m, (int, float)):
            delta[key] = float(m) - float(b)

    report_lines = [
        "# Mitigation Report",
        f"- Strategy: `{strategy}`",
        f"- Protected attribute: `{protected_col}`",
        f"- Privileged value: `{privileged_value}`",
        f"- Unprivileged value: `{unprivileged_value}`",
        "",
        "## Risk Change",
        f"- Before: `{_risk_label(baseline_metrics)}`",
        f"- After: `{_risk_label(mitigated_metrics)}`",
        "",
        "## Metric Delta (After - Before)",
    ]
    report_lines.extend([f"- {k}: {v}" for k, v in delta.items()])

    return {
        "status": "applied",
        "strategy": strategy,
        "baseline": {
            "metrics": _to_json_safe(baseline_metrics),
            "group_summary": _to_json_safe(baseline_summary),
            "risk_level": _risk_label(baseline_metrics),
        },
        "mitigated": {
            "metrics": _to_json_safe(mitigated_metrics),
            "group_summary": _to_json_safe(mitigated_summary),
            "risk_level": _risk_label(mitigated_metrics),
            "mitigation_details": _to_json_safe(mitigation_details),
            "report_markdown": "\n".join(report_lines),
        },
        "comparison": {
            "delta": _to_json_safe(delta),
            "risk_before": _risk_label(baseline_metrics),
            "risk_after": _risk_label(mitigated_metrics),
        },
    }
