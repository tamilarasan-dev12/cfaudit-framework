from cfaudit_framework.frontend.services.api_client import APIClient


class _DummyResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = str(payload)

    def json(self):
        return self._payload


def test_health_sends_api_key_header(monkeypatch):
    captured = {}

    def _fake_get(url, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        return _DummyResponse({"status": "ok"})

    monkeypatch.setattr("cfaudit_framework.frontend.services.api_client.requests.get", _fake_get)

    client = APIClient(base_url="http://localhost:8000", api_key="secret-key")
    payload = client.health()

    assert payload == {"status": "ok"}
    assert captured["url"] == "http://localhost:8000/health"
    assert captured["headers"] == {"x-api-key": "secret-key"}


def test_fairness_audit_sends_api_key_header(monkeypatch):
    captured = {}

    def _fake_post(url, files=None, data=None, timeout=None, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return _DummyResponse({"metrics": {}, "group_summary": {}}, status_code=200)

    monkeypatch.setattr("cfaudit_framework.frontend.services.api_client.requests.post", _fake_post)

    client = APIClient(base_url="http://localhost:8000", api_key="secret-key")
    payload = client.fairness_audit(
        csv_bytes=b"y_pred,gender\n1,M\n0,F\n",
        protected_col="gender",
        privileged_value="M",
        unprivileged_value="F",
        pred_col="y_pred",
    )

    assert "metrics" in payload
    assert captured["url"] == "http://localhost:8000/fairness/audit"
    assert captured["headers"] == {"x-api-key": "secret-key"}
