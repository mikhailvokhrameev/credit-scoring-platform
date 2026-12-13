import httpx
import pytest
from api.models import Experiment

pytestmark = pytest.mark.django_db
REF = {"registered_name": "credit_lgbm", "version": "3"}
OTHER = {"registered_name": "credit_xgb", "version": "7"}


@pytest.fixture
def serving(monkeypatch):
    calls = []
    state = {"fail_second": False, "count": 0}

    def handle(request):
        import json

        calls.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "default": REF,
                    "models": [
                        {
                            "model": r,
                            "snapshot_id": "snap",
                            "run_id": "run-" + r["version"],
                            "feature_set_id": "features",
                            "preprocessing_id": "prep",
                        }
                        for r in [REF, OTHER]
                    ],
                },
            )
        if request.url.path == "/v1/predictions":
            state["count"] += 1
            if state["fail_second"] and state["count"] == 2:
                raise httpx.ReadTimeout("timeout")
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "snapshot_id": body["snapshot_id"],
                    "run_id": "run-" + body["model"]["version"],
                    "feature_set_id": "features",
                    "preprocessing_id": "prep",
                    "probability": 0.2,
                    "threshold": 0.15,
                    "risk_label": "High",
                    "latency_ms": 10,
                    "overrides": body["overrides"],
                    "explanation": {
                        "base_value": 0.1,
                        "output_space": "probability",
                        "feature_names": ["x"],
                        "values": [None],
                        "contributions": [0.1],
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "snapshot_id": "snap",
                "clients": [{"client_id": 100001}],
                "application": {"NAME_INCOME_TYPE": "Working"},
            },
        )

    original = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    return calls, state


@pytest.mark.parametrize(
    "method,path",
    [
        ("post", "/api/models/"),
        ("delete", "/api/models/1/"),
        ("delete", "/api/models/clear/"),
        ("patch", "/api/models/1/"),
    ],
)
def test_catalog_read_only(auth_client, method, path):
    assert getattr(auth_client, method)(path, {}, format="json").status_code == 405


def test_single_default_and_immutable_shared_history(auth_client, second_user, serving):
    r = auth_client.post(
        "/api/experiments/",
        {"sk_id_curr": 100001, "overrides": {"EXT_SOURCE_1": None, "NAME_INCOME_TYPE": "Working"}},
        format="json",
    )
    assert r.status_code == 201, r.data
    exp = Experiment.objects.get()
    assert exp.results[0]["model"] == REF
    assert exp.results[0]["run_id"] == "run-3"
    assert exp.results[0]["overrides"]["EXT_SOURCE_1"] is None
    url = f"/api/experiments/{exp.pk}/"
    assert auth_client.patch(url, {"results": []}, format="json").status_code == 405
    auth_client.force_authenticate(second_user)
    assert auth_client.get(url).status_code == 200
    assert len(auth_client.get("/api/experiments/").data) == 1
    assert auth_client.delete(url).status_code == 204


@pytest.mark.parametrize("error,code", [(httpx.ReadTimeout("timeout"), 504), (httpx.ConnectError("offline"), 503)])
def test_failure_no_record(auth_client, monkeypatch, error, code):
    def fail(*a, **kw):
        raise error

    monkeypatch.setattr(httpx.Client, "request", fail)
    r = auth_client.post("/api/experiments/", {"sk_id_curr": 100001}, format="json")
    assert r.status_code == code
    assert not Experiment.objects.exists()


def test_compare_exact_versions(auth_client, serving):
    r = auth_client.post("/api/compare/", {"sk_id_curr": 100001, "model_a": REF, "model_b": OTHER}, format="json")
    assert r.status_code == 200, r.data
    exp = Experiment.objects.get()
    assert [v["model"] for v in exp.results] == [REF, OTHER]
    assert [v["run_id"] for v in exp.results] == ["run-3", "run-7"]
    assert exp.experiment_type == "compare"


@pytest.mark.parametrize("snapshot", [None, "snap"])
def test_compare_rejects_different_cohorts_without_history(auth_client, serving, monkeypatch, snapshot):
    from api.serving_client import ServingClient

    original = ServingClient.catalog

    def catalog(self):
        value = original(self)
        value["models"][1]["snapshot_id"] = "other-snap"
        return value

    monkeypatch.setattr(ServingClient, "catalog", catalog)
    payload = {"sk_id_curr": 100001, "model_a": REF, "model_b": OTHER}
    if snapshot is not None:
        payload["snapshot_id"] = snapshot
    response = auth_client.post("/api/compare/", payload, format="json")
    assert response.status_code == 400
    assert not Experiment.objects.exists()
    assert not any(call.url.path == "/v1/predictions" for call in serving[0])


def test_compare_partial_failure_is_atomic(auth_client, serving):
    serving[1]["fail_second"] = True
    r = auth_client.post("/api/compare/", {"sk_id_curr": 100001, "model_a": REF, "model_b": OTHER}, format="json")
    assert r.status_code == 504
    assert not Experiment.objects.exists()


@pytest.mark.parametrize("path", ["models/", "clients/presets/", "clients/search/?q=100", "clients/features/100001/"])
def test_proxy_reads(auth_client, serving, path):
    assert auth_client.get("/api/" + path).status_code == 200
    assert serving


@pytest.mark.parametrize("status", [404, 409, 422, 503])
def test_serving_errors_preserve_status(auth_client, monkeypatch, status):
    original = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(
            transport=httpx.MockTransport(lambda request: httpx.Response(status, json={"detail": "upstream error"})),
            **kw,
        ),
    )
    response = auth_client.post("/api/experiments/", {"sk_id_curr": 100001}, format="json")
    assert response.status_code == status
    assert not Experiment.objects.exists()


def test_wrong_run_rejected(auth_client, serving, monkeypatch):
    from api.serving_client import ServingClient

    original = ServingClient.predict

    def wrong_run(self, payload):
        return {**original(self, payload), "run_id": "wrong"}

    monkeypatch.setattr(ServingClient, "predict", wrong_run)
    response = auth_client.post("/api/experiments/", {"sk_id_curr": 100001}, format="json")
    assert response.status_code == 503
    assert not Experiment.objects.exists()


def test_ref_unknown_fields_rejected(auth_client, serving):
    response = auth_client.post(
        "/api/experiments/", {"sk_id_curr": 100001, "model": {**REF, "uri": "/tmp/model"}}, format="json"
    )
    assert response.status_code == 400


@pytest.mark.parametrize(
    "catalog",
    [
        {},
        {"default": REF, "models": None},
        {"default": REF, "models": [{}]},
        {"default": REF, "models": [{"model": REF, "run_id": None}]},
    ],
)
@pytest.mark.parametrize("endpoint", ["/api/models/", "/api/experiments/"])
def test_malformed_catalog_returns_503(auth_client, monkeypatch, catalog, endpoint):
    original = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=catalog)), **kw),
    )
    response = (
        auth_client.get(endpoint)
        if endpoint.endswith("models/")
        else auth_client.post(endpoint, {"sk_id_curr": 100001}, format="json")
    )
    assert response.status_code == 503
    assert not Experiment.objects.exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"overrides": {}},
        {"overrides": {"AMT_CREDIT": True}},
        {"probability": None},
        {"probability": "0.2"},
        {"probability": True},
        {"probability": 1.1},
        {"threshold": None},
        {"threshold": False},
        {"threshold": -1},
        {"latency_ms": "10"},
        {"latency_ms": -1},
        {"risk_label": "Medium"},
        {"explanation": {}},
        {"explanation": {"base_value": None}},
        {
            "explanation": {
                "base_value": 0.1,
                "output_space": "probability",
                "feature_names": ["x"],
                "values": [],
                "contributions": [0.1],
            }
        },
    ],
)
@pytest.mark.parametrize("comparison", [False, True])
def test_invalid_prediction_not_persisted(auth_client, serving, monkeypatch, bad, comparison):
    # Corrupt the HTTP response after the real fixture transport replies.
    with httpx.Client() as client:
        cls = type(client)
    original = cls.request
    count = 0

    def request(self, method, path, **kwargs):
        nonlocal count
        response = original(self, method, path, **kwargs)
        if path == "/v1/predictions":
            count += 1
            if not comparison or count == 3:
                return httpx.Response(200, json={**response.json(), **bad})
        return response

    monkeypatch.setattr(cls, "request", request)
    payload = {"sk_id_curr": 100001, "overrides": {"AMT_CREDIT": 1}}
    if comparison:
        payload.update(model_a=REF, model_b=OTHER)
    response = auth_client.post("/api/compare/" if comparison else "/api/experiments/", payload, format="json")
    assert response.status_code == 503
    assert not Experiment.objects.exists()


def test_client_metadata_forwards_exact_model_and_snapshot(auth_client, serving):
    calls, _ = serving
    response = auth_client.get('/api/clients/features/100001/', {'registered_name':'credit_xgb','version':'7','snapshot_id':'snap'})
    assert response.status_code == 200
    assert calls[-1].url.path == '/v1/clients/100001'
    assert dict(calls[-1].url.params) == {'registered_name':'credit_xgb','version':'7','snapshot_id':'snap'}
