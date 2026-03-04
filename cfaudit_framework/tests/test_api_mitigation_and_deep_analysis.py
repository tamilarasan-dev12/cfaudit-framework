import io

import pandas as pd
from fastapi.testclient import TestClient

from cfaudit_framework.backend.main import app


def test_mitigation_apply_threshold_adjustment_smoke():
    client = TestClient(app)
    df = pd.DataFrame(
        {
            "y_true": [1, 1, 0, 0, 1, 0],
            "y_prob": [0.92, 0.65, 0.55, 0.22, 0.41, 0.33],
            "gender": ["M", "M", "M", "F", "F", "F"],
        }
    )
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"dataset": ("d.csv", buf.getvalue(), "text/csv")}
    data = {
        "strategy": "Threshold Adjustment",
        "protected_col": "gender",
        "privileged_value": "M",
        "unprivileged_value": "F",
        "label_col": "y_true",
        "prob_col": "y_prob",
        "positive_label": "1",
        "threshold": "0.5",
    }
    response = client.post("/mitigation/apply", files=files, data=data)
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "applied"
    assert "baseline" in payload
    assert "mitigated" in payload
    assert "comparison" in payload


def test_deep_analysis_endpoint_smoke():
    client = TestClient(app)
    df = pd.DataFrame(
        {
            "age": [25, 41, 36, 30],
            "income": [40000, 85000, 62000, 54000],
            "target": [0, 1, 1, 0],
            "gender": ["M", "F", "F", "M"],
        }
    )
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"dataset": ("d.csv", buf.getvalue(), "text/csv")}
    data = {
        "protected_col": "gender",
        "treatment_col": "age",
        "outcome_col": "target",
        "counterfactual_index": "0",
        "corr_threshold": "0.2",
    }
    response = client.post("/audit/deep-analysis", files=files, data=data)
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert "causal_analysis" in payload
    assert "explainability" in payload
    assert "data_distribution" in payload
