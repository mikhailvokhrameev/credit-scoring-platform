import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.registry import Registry


def test_unready_and_closed_http_surface():
    with TestClient(create_app(Registry())) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        for path in [
            "/v1/models",
            "/v1/clients/search",
            "/v1/clients/presets",
            "/v1/clients/1",
        ]:
            assert client.get(path).status_code == 503
        for path in ["/v1/models/upload", "/v1/models/delete", "/v1/models/promote"]:
            assert client.post(path).status_code == 404


@pytest.mark.parametrize(
    "mutation",
    [
        {"model": {"registered_name": "m", "version": "champion"}},
        {"model_uri": "file:///tmp/model"},
        {"model": {"registered_name": "../bad", "version": "1"}},
        {"model": {"registered_name": "m", "version": "1", "uri": "https://evil"}},
        {"client_id": True},
        {"overrides": {"AMT_CREDIT": True}},
    ],
)
def test_invalid_requests_fail_before_inference(mutation):
    payload = {
        "client_id": 1,
        "model": {"registered_name": "m", "version": "1"},
        "snapshot_id": "s",
        "overrides": {},
        "explain": False,
    }
    payload.update(mutation)
    with TestClient(create_app(Registry())) as client:
        assert client.post("/v1/predictions", json=payload).status_code == 422


def test_committed_openapi_matches_runtime():
    import json
    from pathlib import Path

    schema = create_app(Registry()).openapi()
    path = Path(__file__).resolve().parents[3] / "contracts/serving.openapi.json"
    assert json.loads(path.read_text()) == schema
    assert set(schema["paths"]) == {
        "/health/live",
        "/health/ready",
        "/v1/models",
        "/v1/clients/presets",
        "/v1/clients/search",
        "/v1/clients/{client_id}",
        "/v1/predictions",
    }


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e400", "1" + "0" * 400])
def test_nonfinite_or_overflow_numbers_are_422(number):
    content = (
        '{"client_id": 1, "model": {"registered_name": "m", "version": "1"}, '
        '"snapshot_id": "s", "overrides": {"AMT_CREDIT": ' + number + "}}"
    )
    with TestClient(create_app(Registry())) as client:
        response = client.post(
            "/v1/predictions",
            content=content,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422
