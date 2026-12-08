import json
import logging

from fastapi.testclient import TestClient

from app.main import create_app
from app.registry import Registry


def test_prediction_logs_context_without_features(releases, caplog):
    registry = Registry()
    registry.reload(releases[1])
    payload = {"client_id": 41, "model": {"registered_name": "logreg", "version": "1"},
               "snapshot_id": "common-synthetic-cohort", "overrides": {"AMT_CREDIT": 1234567}, "explain": False}
    with caplog.at_level(logging.INFO, logger="app.main"), TestClient(create_app(registry)) as client:
        response = client.post("/v1/predictions", json=payload)
        failed = client.post("/v1/predictions", json={**payload, "client_id": 999})
    records = [json.loads(r.message) for r in caplog.records if r.message.startswith('{')]
    assert response.status_code == 200 and failed.status_code == 404
    assert len(records) == 2
    for record in records:
        assert record["request_id"] and record["model_version"] == "1"
        assert record["snapshot_id"] == payload["snapshot_id"] and record["latency_ms"] >= 0
        assert "1234567" not in json.dumps(record) and "client_id" not in record
    assert records[1]["error_type"] == "HTTP_404"
    assert response.headers["x-request-id"] == records[0]["request_id"]


def test_observations_only_include_configured_numeric_features(releases, tmp_path, monkeypatch):
    path = tmp_path / "observations.jsonl"
    monkeypatch.setenv("INFERENCE_OBSERVATIONS_PATH", str(path))
    monkeypatch.setenv("INFERENCE_MONITOR_FEATURES", "AMT_CREDIT,SK_ID_CURR")
    registry = Registry()
    registry.reload(releases[1])
    payload = {"client_id": 41, "model": {"registered_name": "logreg", "version": "1"},
               "snapshot_id": "common-synthetic-cohort", "overrides": {"AMT_CREDIT": 123}, "explain": False}
    with TestClient(create_app(registry)) as client:
        response = client.post("/v1/predictions", json=payload)
    record = json.loads(path.read_text())
    assert record["features"] == {"AMT_CREDIT": 123}
    assert record["probability"] == response.json()["probability"]
    assert record["request_id"] == response.headers["x-request-id"]
