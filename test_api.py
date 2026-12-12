import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402


def test_health_and_score():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        r = client.post("/score", json={"amount": 900, "transaction_type": "card_not_present",
                                        "merchant_category": "electronics", "country": "NG",
                                        "device_risk_score": 0.9, "ip_risk_score": 0.8})
        if r.status_code == 503:
            pytest.skip("model not trained")
        body = r.json()
        assert body["decision"] in {"FLAG", "APPROVE"}
        assert body["latency_ms"] < 100
