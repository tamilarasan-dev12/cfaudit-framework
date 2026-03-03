"""Backend fairness routes scaffold."""
from __future__ import annotations

from typing import Any

import io

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

router = APIRouter(prefix="/fairness")


def _normalize_positive_label(positive_label: str, *references: pd.Series) -> Any:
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


def _to_json_safe(value: Any):
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not np.isfinite(f):
            return None
        return f
    if isinstance(value, dict):
        return {k: _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    return value


@router.post("/audit")
async def audit_fairness(
    dataset: UploadFile = File(...),
    protected_col: str = Form(...),
    privileged_value: str = Form(...),
    unprivileged_value: str = Form(...),
    label_col: str | None = Form(None),
    pred_col: str | None = Form(None),
    prob_col: str | None = Form(None),
    positive_label: str = Form("1"),
    threshold: float = Form(0.5),
    n_bootstrap: int = Form(0),
    ci_level: float = Form(0.95),
    random_seed: int = Form(42),
):
    if not dataset.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are supported")

    raw = await dataset.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {e}")

    required_cols = [protected_col]
    for c in required_cols:
        if c not in df.columns:
            raise HTTPException(status_code=400, detail=f"Missing required column: {c}")

    if pred_col is None and prob_col is None:
        raise HTTPException(status_code=400, detail="Provide at least one of pred_col or prob_col")

    if pred_col is not None and pred_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing pred_col: {pred_col}")
    if prob_col is not None and prob_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing prob_col: {prob_col}")
    if label_col is not None and label_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Missing label_col: {label_col}")

    group = df[protected_col].astype(str).to_numpy()
    pos_label: Any = positive_label

    y_pred = None
    y_pred_series: pd.Series | None = None
    if pred_col is not None:
        y_pred_series = df[pred_col]
        y_pred = y_pred_series.to_numpy()
    elif prob_col is not None:
        y_prob_tmp = pd.to_numeric(df[prob_col], errors="coerce").to_numpy(dtype=float)
        y_pred = (y_prob_tmp >= float(threshold)).astype(int)
        pos_label = 1

    y_true = None
    y_true_series: pd.Series | None = None
    if label_col is not None:
        y_true_series = df[label_col]
        y_true = y_true_series.to_numpy()

    if pred_col is not None:
        pos_label = _normalize_positive_label(positive_label, y_pred_series, y_true_series)

    from cfaudit_framework.core.bias_detection.statistical_parity import statistical_parity_difference
    from cfaudit_framework.core.bias_detection.disparate_impact import disparate_impact

    metrics: dict[str, float] = {}
    metrics["statistical_parity_difference"] = statistical_parity_difference(
        y_pred,
        group,
        privileged_value=privileged_value,
        unprivileged_value=unprivileged_value,
        positive_label=pos_label,
    )
    metrics["disparate_impact"] = disparate_impact(
        y_pred,
        group,
        privileged_value=privileged_value,
        unprivileged_value=unprivileged_value,
        positive_label=pos_label,
    )

    if y_true is not None:
        from cfaudit_framework.core.bias_detection.equal_opportunity import equal_opportunity_difference

        metrics["equal_opportunity_difference"] = equal_opportunity_difference(
            y_true,
            y_pred,
            group,
            privileged_value=privileged_value,
            unprivileged_value=unprivileged_value,
            positive_label=pos_label,
        )

    if prob_col is not None:
        from cfaudit_framework.core.bias_detection.calibration_bias import calibration_bias_difference

        y_prob = pd.to_numeric(df[prob_col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(y_prob).any():
            raise HTTPException(status_code=400, detail="prob_col contains non-numeric values")
        metrics["calibration_bias_difference"] = calibration_bias_difference(
            y_prob,
            group,
            privileged_value=privileged_value,
            unprivileged_value=unprivileged_value,
        )

    def _confusion_stats(y_true_arr: np.ndarray, y_pred_arr: np.ndarray, *, positive: Any):
        tp = int(np.sum((y_true_arr == positive) & (y_pred_arr == positive)))
        tn = int(np.sum((y_true_arr != positive) & (y_pred_arr != positive)))
        fp = int(np.sum((y_true_arr != positive) & (y_pred_arr == positive)))
        fn = int(np.sum((y_true_arr == positive) & (y_pred_arr != positive)))
        return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}

    def _safe_div(num: float, den: float) -> float:
        return float("nan") if den == 0 else float(num / den)

    group_summary: dict[str, dict[str, float]] = {}
    for gv in sorted(set(group.tolist())):
        mask = group == gv
        if mask.sum() == 0:
            continue

        sel_rate = float(np.mean(y_pred[mask] == pos_label))
        group_summary[str(gv)] = {
            "n": float(mask.sum()),
            "selection_rate": sel_rate,
        }

        if y_true is not None:
            stats = _confusion_stats(np.asarray(y_true)[mask], np.asarray(y_pred)[mask], positive=pos_label)
            tpr = _safe_div(stats["tp"], stats["tp"] + stats["fn"])
            fpr = _safe_div(stats["fp"], stats["fp"] + stats["tn"])
            precision = _safe_div(stats["tp"], stats["tp"] + stats["fp"])
            recall = tpr
            group_summary[str(gv)].update(
                {
                    "tpr": tpr,
                    "fpr": fpr,
                    "precision": precision,
                    "recall": recall,
                }
            )

    if y_true is not None:
        priv = str(privileged_value)
        unpriv = str(unprivileged_value)

        def _get(m: str, g: str) -> float:
            return float(group_summary.get(g, {}).get(m, float("nan")))

        metrics["tpr_gap"] = _get("tpr", unpriv) - _get("tpr", priv)
        metrics["fpr_gap"] = _get("fpr", unpriv) - _get("fpr", priv)

    ci: dict[str, dict[str, float]] = {}
    if n_bootstrap and n_bootstrap > 0:
        if not (0.0 < ci_level < 1.0):
            raise HTTPException(status_code=400, detail="ci_level must be between 0 and 1")

        rng = np.random.default_rng(int(random_seed))

        def _compute_metrics(d: pd.DataFrame) -> dict[str, float]:
            g = d[protected_col].astype(str).to_numpy()
            local_pos: Any = pos_label

            if pred_col is not None:
                yp = d[pred_col].to_numpy()
            else:
                yp_prob = pd.to_numeric(d[prob_col], errors="coerce").to_numpy(dtype=float)
                yp = (yp_prob >= float(threshold)).astype(int)
                local_pos = 1

            out: dict[str, float] = {
                "statistical_parity_difference": statistical_parity_difference(
                    yp,
                    g,
                    privileged_value=privileged_value,
                    unprivileged_value=unprivileged_value,
                    positive_label=local_pos,
                ),
                "disparate_impact": disparate_impact(
                    yp,
                    g,
                    privileged_value=privileged_value,
                    unprivileged_value=unprivileged_value,
                    positive_label=local_pos,
                ),
            }

            if label_col is not None:
                yt = d[label_col].to_numpy()
                from cfaudit_framework.core.bias_detection.equal_opportunity import equal_opportunity_difference

                out["equal_opportunity_difference"] = equal_opportunity_difference(
                    yt,
                    yp,
                    g,
                    privileged_value=privileged_value,
                    unprivileged_value=unprivileged_value,
                    positive_label=local_pos,
                )
            if prob_col is not None:
                from cfaudit_framework.core.bias_detection.calibration_bias import calibration_bias_difference

                yp_prob2 = pd.to_numeric(d[prob_col], errors="coerce").to_numpy(dtype=float)
                if not np.isnan(yp_prob2).any():
                    out["calibration_bias_difference"] = calibration_bias_difference(
                        yp_prob2,
                        g,
                        privileged_value=privileged_value,
                        unprivileged_value=unprivileged_value,
                    )
            return out

        samples: dict[str, list[float]] = {k: [] for k in metrics.keys()}
        n = df.shape[0]
        for _ in range(int(n_bootstrap)):
            idx = rng.integers(0, n, size=n)
            m = _compute_metrics(df.iloc[idx])
            for k in samples.keys():
                samples[k].append(float(m.get(k, float("nan"))))

        alpha = (1.0 - float(ci_level)) / 2.0
        lo_q = 100.0 * alpha
        hi_q = 100.0 * (1.0 - alpha)
        for k, vals in samples.items():
            arr = np.asarray(vals, dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                continue
            ci[k] = {
                "low": float(np.percentile(arr, lo_q)),
                "high": float(np.percentile(arr, hi_q)),
            }

    report = "\n".join(
        [
            "# CFAudit Fairness Report",
            f"- Protected attribute: `{protected_col}`",
            f"- Privileged value: `{privileged_value}`",
            f"- Unprivileged value: `{unprivileged_value}`",
            f"- Threshold: `{threshold}`" if prob_col is not None else "- Threshold: `N/A`",
            "\n## Metrics",
        ]
        + [f"- {k}: {v}" for k, v in metrics.items()]
    )

    return {
        "n_rows": int(df.shape[0]),
        "protected_col": protected_col,
        "metrics": _to_json_safe(metrics),
        "metrics_ci": _to_json_safe(ci),
        "group_summary": _to_json_safe(group_summary),
        "report_markdown": report,
    }
