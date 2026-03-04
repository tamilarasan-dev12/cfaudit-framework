"""Unified audit orchestrator for end-to-end governance analysis."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from cfaudit_framework.core.bias_detection.calibration_bias import calibration_bias_difference
from cfaudit_framework.core.bias_detection.disparate_impact import disparate_impact
from cfaudit_framework.core.bias_detection.equal_opportunity import equal_opportunity_difference
from cfaudit_framework.core.bias_detection.statistical_parity import statistical_parity_difference
from cfaudit_framework.core.causal_engine.causal_graph_builder import build_causal_graph
from cfaudit_framework.core.causal_engine.counterfactual_analysis import generate_counterfactuals
from cfaudit_framework.core.causal_engine.do_calculus import estimate_causal_effect
from cfaudit_framework.core.explainability.feature_importance import compute_feature_importance
from cfaudit_framework.core.explainability.lime_explainer import explain_with_lime
from cfaudit_framework.core.explainability.shap_explainer import explain_with_shap
from cfaudit_framework.core.mitigation.in_processing import adversarial_debiasing
from cfaudit_framework.core.mitigation.post_processing import calibrate_outputs
from cfaudit_framework.core.mitigation.pre_processing import reweight
from cfaudit_framework.models.model_loader import load_model


@dataclass(slots=True)
class OrchestratorConfig:
    """Configuration used by the unified audit pipeline."""

    model_path: str | None = None
    model: Any | None = None
    dataset_path: str | None = None
    dataset: pd.DataFrame | None = None
    feature_cols: list[str] | None = None
    label_col: str | None = None
    pred_col: str | None = None
    prob_col: str | None = None
    protected_col: str | None = None
    privileged_value: Any | None = None
    unprivileged_value: Any | None = None
    positive_label: Any = 1
    threshold: float = 0.5
    run_shap: bool = False
    run_lime: bool = False
    shap_sample_size: int = 200
    causal_treatment: str | None = None
    causal_outcome: str | None = None
    causal_corr_threshold: float = 0.3
    counterfactual_index: int = 0
    counterfactual_protected_key: str | None = None
    mitigation_strategy: str = "reweight"
    preview_rows: int = 5
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OrchestratorConfig":
        return cls(**payload)


class UnifiedAuditOrchestrator:
    """Runs the full model audit lifecycle and returns one structured report."""

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self.model: Any | None = config.model
        self.df: pd.DataFrame | None = None
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def run(self) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        started_clock = perf_counter()

        model_result = self._run_stage("load_model", self.load_model)
        dataset_result = self._run_stage("load_dataset", self.load_dataset)
        fairness_result = self._run_stage("fairness_metrics", self.run_fairness_metrics)
        explainability_result = self._run_stage("explainability", self.run_explainability)
        causal_result = self._run_stage("causal_analysis", self.run_causal_analysis)
        mitigation_result = self._run_stage("mitigation", self.apply_mitigation)

        report = self.generate_final_structured_report(
            started_at=started_at,
            duration_seconds=perf_counter() - started_clock,
            model_result=model_result,
            dataset_result=dataset_result,
            fairness_result=fairness_result,
            explainability_result=explainability_result,
            causal_result=causal_result,
            mitigation_result=mitigation_result,
        )
        return _to_json_safe(report)

    def load_model(self) -> dict[str, Any]:
        if self.model is not None:
            return {
                "status": "loaded",
                "source": "in_memory",
                "model_type": type(self.model).__name__,
            }
        if not self.config.model_path:
            self.warnings.append("No model provided. Model-dependent stages may be skipped.")
            return {"status": "skipped", "reason": "model_path not provided"}

        model = load_model(self.config.model_path)
        self.model = model
        return {
            "status": "loaded",
            "source": str(Path(self.config.model_path).expanduser()),
            "model_type": type(model).__name__,
        }

    def load_dataset(self) -> dict[str, Any]:
        if self.config.dataset is not None:
            df = self.config.dataset.copy()
            source = "in_memory"
        elif self.config.dataset_path:
            path = Path(self.config.dataset_path).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"Dataset file not found: {path}")
            df = pd.read_csv(path)
            source = str(path)
        else:
            raise ValueError("dataset or dataset_path must be provided")

        self.df = df
        return {
            "status": "loaded",
            "source": source,
            "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
            "columns": list(df.columns),
            "preview": df.head(max(self.config.preview_rows, 1)).to_dict(orient="records"),
        }

    def run_fairness_metrics(self) -> dict[str, Any]:
        df = self._require_dataset()
        cfg = self.config
        if not cfg.protected_col or cfg.protected_col not in df.columns:
            self.warnings.append("Fairness stage skipped: missing protected_col.")
            return {"status": "skipped", "reason": "protected_col missing or invalid"}
        if cfg.privileged_value is None or cfg.unprivileged_value is None:
            self.warnings.append("Fairness stage skipped: privileged/unprivileged values are required.")
            return {"status": "skipped", "reason": "group values not configured"}

        preds = self._resolve_predictions(df)
        y_pred = preds["y_pred"]
        y_prob = preds.get("y_prob")
        y_true = preds.get("y_true")
        pos_label = preds.get("positive_label", cfg.positive_label)
        group = df[cfg.protected_col].astype(str).to_numpy()

        metrics: dict[str, Any] = {
            "statistical_parity_difference": statistical_parity_difference(
                y_pred,
                group,
                privileged_value=str(cfg.privileged_value),
                unprivileged_value=str(cfg.unprivileged_value),
                positive_label=pos_label,
            ),
            "disparate_impact": disparate_impact(
                y_pred,
                group,
                privileged_value=str(cfg.privileged_value),
                unprivileged_value=str(cfg.unprivileged_value),
                positive_label=pos_label,
            ),
        }
        if y_true is not None:
            metrics["equal_opportunity_difference"] = equal_opportunity_difference(
                y_true,
                y_pred,
                group,
                privileged_value=str(cfg.privileged_value),
                unprivileged_value=str(cfg.unprivileged_value),
                positive_label=pos_label,
            )
        if y_prob is not None:
            metrics["calibration_bias_difference"] = calibration_bias_difference(
                y_prob,
                group,
                privileged_value=str(cfg.privileged_value),
                unprivileged_value=str(cfg.unprivileged_value),
            )

        group_summary = self._compute_group_summary(
            y_pred=y_pred,
            y_true=y_true,
            group=group,
            positive_label=pos_label,
        )
        return {
            "status": "completed",
            "metrics": metrics,
            "group_summary": group_summary,
            "risk_level": self._infer_risk_level(metrics),
        }

    def run_explainability(self) -> dict[str, Any]:
        df = self._require_dataset()
        if self.model is None:
            self.warnings.append("Explainability skipped: model not loaded.")
            return {"status": "skipped", "reason": "model unavailable"}

        feature_cols = self._resolve_feature_cols(df)
        if not feature_cols:
            self.warnings.append("Explainability skipped: no feature columns resolved.")
            return {"status": "skipped", "reason": "no feature columns"}

        X = df[feature_cols]
        output: dict[str, Any] = {
            "status": "completed",
            "feature_importance": compute_feature_importance(self.model, X),
        }

        if self.config.run_shap:
            shap_rows = max(int(self.config.shap_sample_size), 1)
            shap_frame = X.head(shap_rows)
            try:
                output["shap"] = explain_with_shap(self.model, shap_frame)
            except Exception as exc:
                output["shap"] = {"status": "failed", "error": str(exc)}
                self.warnings.append(f"SHAP execution failed: {exc}")

        if self.config.run_lime:
            try:
                output["lime"] = explain_with_lime(self.model, X.iloc[0].to_dict())
            except Exception as exc:
                output["lime"] = {"status": "failed", "error": str(exc)}
                self.warnings.append(f"LIME execution failed: {exc}")

        return output

    def run_causal_analysis(self) -> dict[str, Any]:
        df = self._require_dataset()
        graph = build_causal_graph(df, corr_threshold=float(self.config.causal_corr_threshold))
        treatment, outcome = self._resolve_treatment_outcome(df)

        effect = None
        if treatment and outcome:
            effect = estimate_causal_effect(df, treatment=treatment, outcome=outcome)
        else:
            self.warnings.append("Causal effect skipped: treatment/outcome columns unavailable.")

        counterfactuals: list[dict[str, Any]] = []
        protected_key = self.config.counterfactual_protected_key or self.config.protected_col
        if protected_key and protected_key in df.columns and not df.empty:
            idx = int(np.clip(self.config.counterfactual_index, 0, len(df) - 1))
            instance = df.iloc[idx].to_dict()
            counterfactuals = generate_counterfactuals(instance, protected_key=protected_key)
            if not counterfactuals:
                self.warnings.append("Counterfactual generation returned no candidates.")
        else:
            self.warnings.append("Counterfactual generation skipped: protected key unavailable.")

        return {
            "status": "completed",
            "graph": graph,
            "treatment": treatment,
            "outcome": outcome,
            "estimated_effect": effect,
            "counterfactuals": counterfactuals,
        }

    def apply_mitigation(self) -> dict[str, Any]:
        df = self._require_dataset()
        strategy = str(self.config.mitigation_strategy or "none").strip().lower()
        if strategy in {"none", "skip", ""}:
            return {"status": "skipped", "strategy": "none"}

        if strategy in {"reweight", "pre_processing", "pre-processing"}:
            mitigated = reweight(df.copy())
            return {
                "status": "completed",
                "strategy": "reweight",
                "artifact_type": "dataset",
                "shape": getattr(mitigated, "shape", None),
            }

        if strategy in {"adversarial_debiasing", "in_processing", "in-processing"}:
            if self.model is None:
                self.warnings.append("In-processing mitigation skipped: model unavailable.")
                return {"status": "skipped", "strategy": strategy, "reason": "model unavailable"}
            updated_model = adversarial_debiasing(self.model, df)
            self.model = updated_model
            return {
                "status": "completed",
                "strategy": "adversarial_debiasing",
                "artifact_type": "model",
                "model_type": type(updated_model).__name__,
            }

        if strategy in {"calibrate_outputs", "post_processing", "post-processing"}:
            preds = self._resolve_predictions(df)
            scores = preds.get("y_prob")
            if scores is None:
                scores = preds["y_pred"]
            calibrated = calibrate_outputs(scores)
            preview = np.asarray(calibrated).tolist()[: max(self.config.preview_rows, 1)]
            return {
                "status": "completed",
                "strategy": "calibrate_outputs",
                "artifact_type": "scores",
                "preview": preview,
            }

        self.warnings.append(f"Unknown mitigation strategy: {self.config.mitigation_strategy}")
        return {
            "status": "skipped",
            "strategy": str(self.config.mitigation_strategy),
            "reason": "unknown strategy",
        }

    def generate_final_structured_report(
        self,
        *,
        started_at: datetime,
        duration_seconds: float,
        model_result: dict[str, Any],
        dataset_result: dict[str, Any],
        fairness_result: dict[str, Any],
        explainability_result: dict[str, Any],
        causal_result: dict[str, Any],
        mitigation_result: dict[str, Any],
    ) -> dict[str, Any]:
        finished_at = datetime.now(timezone.utc)
        risk_level = "unknown"
        fairness_metrics = fairness_result.get("result", {}).get("metrics")
        if isinstance(fairness_metrics, dict):
            risk_level = self._infer_risk_level(fairness_metrics)

        failures = [
            stage for stage in [model_result, dataset_result, fairness_result, explainability_result, causal_result, mitigation_result]
            if stage.get("status") == "failed"
        ]

        return {
            "pipeline": {
                "name": "Unified Audit Orchestrator",
                "version": "1.0.0",
                "started_at_utc": started_at.isoformat(),
                "finished_at_utc": finished_at.isoformat(),
                "duration_seconds": round(float(duration_seconds), 6),
                "status": "failed" if failures else "completed",
            },
            "summary": {
                "risk_level": risk_level,
                "error_count": len(self.errors),
                "warning_count": len(self.warnings),
            },
            "stages": {
                "load_model": model_result,
                "load_dataset": dataset_result,
                "fairness_metrics": fairness_result,
                "explainability": explainability_result,
                "causal_analysis": causal_result,
                "mitigation": mitigation_result,
            },
            "metadata": self.config.metadata,
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def _run_stage(self, stage_name: str, func) -> dict[str, Any]:
        start = perf_counter()
        try:
            result = func()
            status = str(result.get("status", "completed")) if isinstance(result, dict) else "completed"
            return {
                "stage": stage_name,
                "status": status,
                "duration_seconds": round(perf_counter() - start, 6),
                "result": result,
            }
        except Exception as exc:
            self.errors.append(f"{stage_name}: {exc}")
            return {
                "stage": stage_name,
                "status": "failed",
                "duration_seconds": round(perf_counter() - start, 6),
                "result": {"error": str(exc)},
            }

    def _require_dataset(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Dataset not loaded. Run load_dataset first.")
        return self.df

    def _resolve_feature_cols(self, df: pd.DataFrame) -> list[str]:
        if self.config.feature_cols:
            valid = [c for c in self.config.feature_cols if c in df.columns]
            missing = sorted(set(self.config.feature_cols) - set(valid))
            if missing:
                self.warnings.append(f"Ignoring missing feature columns: {missing}")
            if valid:
                return valid

        excluded = {self.config.label_col, self.config.pred_col, self.config.prob_col, self.config.protected_col}
        inferred = [c for c in df.columns if c not in excluded]
        if inferred:
            return inferred
        return list(df.columns)

    def _resolve_predictions(self, df: pd.DataFrame) -> dict[str, Any]:
        cfg = self.config
        out: dict[str, Any] = {"positive_label": cfg.positive_label}

        y_true = None
        if cfg.label_col and cfg.label_col in df.columns:
            y_true = df[cfg.label_col].to_numpy()
        out["y_true"] = y_true

        if cfg.pred_col and cfg.pred_col in df.columns:
            y_pred = df[cfg.pred_col].to_numpy()
            out["y_pred"] = y_pred
            if cfg.prob_col and cfg.prob_col in df.columns:
                out["y_prob"] = pd.to_numeric(df[cfg.prob_col], errors="coerce").to_numpy(dtype=float)
            return out

        if cfg.prob_col and cfg.prob_col in df.columns:
            y_prob = pd.to_numeric(df[cfg.prob_col], errors="coerce").to_numpy(dtype=float)
            y_pred = (y_prob >= float(cfg.threshold)).astype(int)
            out["y_prob"] = y_prob
            out["y_pred"] = y_pred
            out["positive_label"] = 1
            return out

        if self.model is None:
            raise RuntimeError("No prediction source. Provide pred_col/prob_col or load a model.")

        feature_cols = self._resolve_feature_cols(df)
        X = df[feature_cols]
        if not hasattr(self.model, "predict"):
            raise RuntimeError("Loaded model does not implement predict")

        y_pred = self.model.predict(X)
        out["y_pred"] = np.asarray(y_pred)
        if hasattr(self.model, "predict_proba"):
            try:
                proba = self.model.predict_proba(X)
                if hasattr(proba, "shape") and len(proba.shape) == 2 and proba.shape[1] >= 2:
                    out["y_prob"] = np.asarray(proba[:, 1], dtype=float)
            except Exception:
                pass
        return out

    def _resolve_treatment_outcome(self, df: pd.DataFrame) -> tuple[str | None, str | None]:
        treatment = self.config.causal_treatment
        outcome = self.config.causal_outcome
        if treatment and treatment not in df.columns:
            self.warnings.append(f"Configured treatment column not found: {treatment}")
            treatment = None
        if outcome and outcome not in df.columns:
            self.warnings.append(f"Configured outcome column not found: {outcome}")
            outcome = None

        if treatment and outcome:
            return treatment, outcome

        numeric_cols = list(df.select_dtypes(include=["number"]).columns)
        if len(numeric_cols) >= 2:
            return numeric_cols[0], numeric_cols[1]
        if len(df.columns) >= 2:
            return str(df.columns[0]), str(df.columns[1])
        return None, None

    @staticmethod
    def _compute_group_summary(
        *,
        y_pred: Any,
        y_true: Any | None,
        group: np.ndarray,
        positive_label: Any,
    ) -> dict[str, dict[str, float]]:
        y_pred_arr = np.asarray(y_pred)
        y_true_arr = np.asarray(y_true) if y_true is not None else None
        out: dict[str, dict[str, float]] = {}

        for group_value in sorted(set(group.tolist())):
            mask = group == group_value
            if int(mask.sum()) == 0:
                continue

            selection_rate = float(np.mean(y_pred_arr[mask] == positive_label))
            row: dict[str, float] = {
                "n": float(mask.sum()),
                "selection_rate": selection_rate,
            }

            if y_true_arr is not None:
                yt = y_true_arr[mask]
                yp = y_pred_arr[mask]
                tp = int(np.sum((yt == positive_label) & (yp == positive_label)))
                tn = int(np.sum((yt != positive_label) & (yp != positive_label)))
                fp = int(np.sum((yt != positive_label) & (yp == positive_label)))
                fn = int(np.sum((yt == positive_label) & (yp != positive_label)))
                row["tpr"] = _safe_div(tp, tp + fn)
                row["fpr"] = _safe_div(fp, fp + tn)
                row["precision"] = _safe_div(tp, tp + fp)
                row["recall"] = row["tpr"]

            out[str(group_value)] = row
        return out

    @staticmethod
    def _infer_risk_level(metrics: dict[str, Any]) -> str:
        def _num(name: str) -> float | None:
            val = metrics.get(name)
            if isinstance(val, (int, float)):
                return float(val)
            return None

        spd = abs(_num("statistical_parity_difference") or 0.0)
        di = _num("disparate_impact")
        eod = abs(_num("equal_opportunity_difference") or 0.0)

        high = (
            spd > 0.2
            or eod > 0.2
            or (di is not None and (di < 0.8 or di > 1.25))
        )
        if high:
            return "high"

        moderate = (
            spd > 0.1
            or eod > 0.1
            or (di is not None and (di < 0.9 or di > 1.1))
        )
        if moderate:
            return "moderate"
        return "low"


def run_unified_audit(config: OrchestratorConfig | dict[str, Any]) -> dict[str, Any]:
    """Convenience function for one-call execution."""
    cfg = OrchestratorConfig.from_dict(config) if isinstance(config, dict) else config
    orchestrator = UnifiedAuditOrchestrator(cfg)
    return orchestrator.run()


def _safe_div(num: int | float, den: int | float) -> float:
    return float("nan") if den == 0 else float(num / den)


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if not np.isfinite(f):
            return None
        return f
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value
