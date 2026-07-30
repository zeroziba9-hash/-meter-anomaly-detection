import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_flags_high_usage_as_pattern_anomaly():
    payload = {
        "timestamp": "2024-01-15T21:00:00",
        "global_active_power": 4.8,
        "rolling_mean_24h": 1.6,
        "rolling_std_24h": 0.7,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_pattern_anomaly"] is True
    assert body["zscore_24h"] > 0


def test_predict_flags_low_usage():
    payload = {
        "timestamp": "2024-01-15T21:00:00",
        "global_active_power": 0.15,
        "rolling_mean_24h": 0.2,
        "rolling_std_24h": 0.1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["is_low_usage"] is True


def test_predict_rejects_zero_std():
    payload = {
        "timestamp": "2024-01-15T21:00:00",
        "global_active_power": 1.0,
        "rolling_mean_24h": 1.0,
        "rolling_std_24h": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
