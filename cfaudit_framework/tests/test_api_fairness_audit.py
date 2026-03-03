import io

import pandas as pd
from fastapi.testclient import TestClient

from cfaudit_framework.backend.main import app


def test_fairness_audit_endpoint_smoke():
    client = TestClient(app)
    df = pd.DataFrame(
        {
            "y_true": [1, 0, 1, 0],
            "y_pred": [1, 1, 0, 0],
            "gender": ["M", "M", "F", "F"],
        }
    )
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"dataset": ("d.csv", buf.getvalue(), "text/csv")}
    data = {
        "protected_col": "gender",
        "privileged_value": "M",
        "unprivileged_value": "F",
        "label_col": "y_true",
        "pred_col": "y_pred",
        "positive_label": "1",
        "threshold": "0.5",
        "n_bootstrap": "0",
        "ci_level": "0.95",
    }

    r = client.post("/fairness/audit", files=files, data=data)
    assert r.status_code == 200
    payload = r.json()
    assert "metrics" in payload
    assert "group_summary" in payload


def test_fairness_audit_positive_label_coercion_for_numeric_predictions():
    client = TestClient(app)
    df = pd.DataFrame(
        {
            "y_pred": [1, 1, 0, 0],
            "gender": ["M", "M", "F", "F"],
        }
    )
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"dataset": ("d.csv", buf.getvalue(), "text/csv")}
    data = {
        "protected_col": "gender",
        "privileged_value": "M",
        "unprivileged_value": "F",
        "pred_col": "y_pred",
        "positive_label": "1",
        "threshold": "0.5",
        "n_bootstrap": "0",
        "ci_level": "0.95",
    }

    r = client.post("/fairness/audit", files=files, data=data)
    assert r.status_code == 200
    payload = r.json()
    assert payload["metrics"]["statistical_parity_difference"] == -1.0
    assert payload["metrics"]["disparate_impact"] == 0.0
