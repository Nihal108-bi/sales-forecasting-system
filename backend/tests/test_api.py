"""API smoke tests."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_states_endpoint_returns_list():
    r = client.get("/states")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["states"], list)
    assert "count" in body


def test_forecast_404_for_unknown_state():
    r = client.post("/forecast", json={"state": "Atlantis", "horizon_weeks": 4})
    assert r.status_code == 404


def test_forecast_validates_horizon():
    r = client.post("/forecast", json={"state": "X", "horizon_weeks": 0})
    assert r.status_code == 422  # pydantic validation
