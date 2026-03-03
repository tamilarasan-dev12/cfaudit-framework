"""Simple API client for the frontend (placeholder)."""
import requests

class APIClient:
    def __init__(self, base_url: str = "http://localhost:8000", api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip() if api_key else None

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"x-api-key": self.api_key}

    def health(self):
        try:
            r = requests.get(f"{self.base_url}/health", headers=self._headers(), timeout=8)
            return r.json()
        except Exception:
            return {"error": "unreachable"}

    def fairness_audit(
        self,
        *,
        csv_bytes: bytes,
        protected_col: str,
        privileged_value: str,
        unprivileged_value: str,
        label_col: str | None = None,
        pred_col: str | None = None,
        prob_col: str | None = None,
        positive_label: str = "1",
        threshold: float = 0.5,
        n_bootstrap: int = 0,
        ci_level: float = 0.95,
        filename: str = "dataset.csv",
        timeout_seconds: int = 60,
    ):
        files = {"dataset": (filename, csv_bytes, "text/csv")}
        data = {
            "protected_col": protected_col,
            "privileged_value": privileged_value,
            "unprivileged_value": unprivileged_value,
            "positive_label": positive_label,
            "threshold": str(threshold),
            "n_bootstrap": str(n_bootstrap),
            "ci_level": str(ci_level),
        }
        if label_col:
            data["label_col"] = label_col
        if pred_col:
            data["pred_col"] = pred_col
        if prob_col:
            data["prob_col"] = prob_col

        r = requests.post(
            f"{self.base_url}/fairness/audit",
            files=files,
            data=data,
            timeout=timeout_seconds,
            headers=self._headers(),
        )
        try:
            payload = r.json()
        except Exception:
            payload = {"detail": r.text}

        if not r.ok:
            detail = payload.get("detail", "Request failed") if isinstance(payload, dict) else "Request failed"
            raise RuntimeError(f"Backend error ({r.status_code}): {detail}")
        return payload

    def model_infer(
        self,
        *,
        model_bytes: bytes,
        model_filename: str,
        csv_bytes: bytes,
        csv_filename: str,
        feature_cols: list[str],
        label_col: str | None = None,
        timeout_seconds: int = 120,
    ):
        files = {
            "model_file": (model_filename, model_bytes, "application/octet-stream"),
            "dataset": (csv_filename, csv_bytes, "text/csv"),
        }
        data = {
            "feature_cols": ",".join(feature_cols),
        }
        if label_col:
            data["label_col"] = label_col

        r = requests.post(
            f"{self.base_url}/audit/infer",
            files=files,
            data=data,
            timeout=timeout_seconds,
            headers=self._headers(),
        )
        try:
            payload = r.json()
        except Exception:
            payload = {"detail": r.text}
        if not r.ok:
            detail = payload.get("detail", "Request failed") if isinstance(payload, dict) else "Request failed"
            raise RuntimeError(f"Backend error ({r.status_code}): {detail}")
        return payload
