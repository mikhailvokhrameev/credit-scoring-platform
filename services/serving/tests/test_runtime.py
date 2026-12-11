import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from conftest import digest
from fastapi.testclient import TestClient
from scipy.special import expit
from src.features.scenarios import build_scenario_features

from app.main import create_app
from app.registry import Registry


def payload(name="logreg", **changes):
    result = {
        "client_id": 41,
        "model": {"registered_name": name, "version": "1"},
        "snapshot_id": "common-synthetic-cohort",
        "overrides": {},
        "explain": True,
    }
    result.update(changes)
    return result


@pytest.fixture
def registry(releases):
    result = Registry()
    result.reload(releases[1])
    return result


@pytest.mark.parametrize("name", ["logreg", "lgbm", "xgb", "catboost"])
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"AMT_CREDIT": 150.0, "EXT_SOURCE_1": None},
        {"DAYS_BIRTH": None},
        {
            "FLAG_OWN_CAR": "No",
            "NAME_EDUCATION_TYPE": "Unseen education",
            "DAYS_BIRTH": -10000.5,
        },
    ],
)
def test_offline_parity_and_explanation(name, overrides, releases, registry):
    _root, _path, manifest, models, builder, tables = releases
    expected = build_scenario_features(
        tables["application_test"].iloc[:1],
        overrides,
        builder,
        builder.history_features(tables),
    ).astype(float)
    probability = models[name].predict_proba(expected)[0]
    with TestClient(create_app(registry)) as client:
        response = client.post(
            "/v1/predictions", json=payload(name, overrides=overrides)
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["probability"] == pytest.approx(probability, rel=1e-7, abs=1e-8)
    assert data["risk_label"] == ("Low" if probability < 0.4 else "High")
    assert data["threshold"] == 0.4
    assert data["model"] == {"registered_name": name, "version": "1"}
    assert data["run_id"] == next(
        e["run_id"] for e in manifest["models"] if e["registered_name"] == name
    )
    assert (
        data["feature_set_id"] and data["preprocessing_id"] and data["latency_ms"] >= 0
    )
    explanation = data["explanation"]
    total = explanation["base_value"] + sum(explanation["contributions"])
    reconstructed = expit(total) if explanation["output_space"] == "log_odds" else total
    assert reconstructed == pytest.approx(probability, abs=1e-6)
    assert (
        len(explanation["feature_names"])
        == len(explanation["values"])
        == len(explanation["contributions"])
    )
    assert data["overrides"] == overrides
    if any(value is None for value in overrides.values()):
        assert None in explanation["values"]


def test_catalog_clients_errors_and_null(registry):
    with TestClient(create_app(registry)) as client:
        assert client.get("/health/ready").status_code == 200
        catalog = client.get("/v1/models").json()
        assert len(catalog["models"]) == 4
        assert catalog["default"] == {"registered_name": "logreg", "version": "1"}
        assert client.get("/v1/clients/presets").status_code == 200
        assert (
            client.get("/v1/clients/search", params={"q": "41"}).json()["clients"][0][
                "client_id"
            ]
            == 41
        )
        assert client.get("/v1/clients/41").json()["application"]["AMT_CREDIT"] > 0
        assert client.get("/v1/clients/999").status_code == 404
        assert (
            client.post("/v1/predictions", json=payload(client_id=999)).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/predictions", json=payload(snapshot_id="other")
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/v1/predictions",
                json=payload(model={"registered_name": "absent", "version": "1"}),
            ).status_code
            == 503
        )
        for overrides in [{"UNKNOWN": 1}, {"DAYS_BIRTH": 2}, {"NAME_INCOME_TYPE": 4}]:
            assert (
                client.post(
                    "/v1/predictions", json=payload(overrides=overrides)
                ).status_code
                == 422
            )
        data = client.post("/v1/predictions", json=payload(explain=False)).json()
        assert data["explanation"] is None
        assert (
            client.post(
                "/v1/predictions", json=payload(overrides={"AMT_CREDIT": None})
            ).status_code
            == 200
        )


def test_catalog_lists_two_versions_with_exact_run_and_training_date(releases):
    root, _, original, *_ = releases
    manifest = copy.deepcopy(original)
    first, second = manifest['models'][:2]
    second['registered_name'] = first['registered_name']
    second['version'] = '2'
    manifest['models'] = [first, second]
    path = root / 'two-versions.json'
    path.write_text(json.dumps(manifest))
    registry = Registry()
    registry.reload(path)
    with TestClient(create_app(registry)) as client:
        models = client.get('/v1/models').json()['models']
    assert [item['model']['version'] for item in models] == ['1', '2']
    assert [item['run_id'] for item in models] == [first['run_id'], second['run_id']]
    assert all(item['trained_at'] for item in models)


@pytest.mark.parametrize(
    "mutation", ["checksum", "identity", "schema", "uri", "duplicate", "default"]
)
def test_bad_release_preserves_active(mutation, releases, registry, tmp_path):
    import shutil

    root, _, original, *_ = releases
    target = tmp_path / "copy"
    shutil.copytree(root, target)
    changed = copy.deepcopy(original)
    entry = changed["models"][0]
    if mutation == "checksum":
        (target / entry["snapshot"] / "features.parquet").write_bytes(b"broken")
    elif mutation in {"identity", "schema"}:
        snapshot = target / entry["snapshot"] / "manifest.json"
        view = json.loads(snapshot.read_text())
        if mutation == "identity":
            view["preprocessing_id"] = "bad"
        else:
            view["schema"] = view["schema"][:-1]
        snapshot.write_text(json.dumps(view))
        entry["snapshot_checksum"] = digest(snapshot)
    elif mutation == "uri":
        entry["bundle"] = "file:///tmp/untrusted"
    elif mutation == "duplicate":
        changed["models"].append(entry)
    else:
        changed["default"]["version"] = "999"
    path = target / "release.json"
    path.write_text(json.dumps(changed))
    previous = registry.active
    with pytest.raises(ValueError):
        registry.reload(path)
    assert registry.active is previous


def test_incomplete_raw_schema_rejected_before_ready(releases, tmp_path):
    import shutil

    root, _, manifest, *_ = releases
    target = tmp_path / "copy"
    shutil.copytree(root, target)
    changed = copy.deepcopy(manifest)
    entry = changed["models"][0]
    snapshot = target / entry["snapshot"]
    frame = pd.read_parquet(snapshot / "application.parquet").drop(columns="AMT_CREDIT")
    frame.to_parquet(snapshot / "application.parquet")
    meta = json.loads((snapshot / "manifest.json").read_text())
    meta["checksums"]["application.parquet"] = digest(snapshot / "application.parquet")
    (snapshot / "manifest.json").write_text(json.dumps(meta))
    entry["snapshot_checksum"] = digest(snapshot / "manifest.json")
    path = target / "release.json"
    path.write_text(json.dumps(changed))
    registry = Registry()
    with pytest.raises(ValueError, match="schema|Missing"):
        registry.reload(path)
    assert registry.active is None


def test_atomic_activation_and_inflight_request(
    registry, releases, tmp_path, monkeypatch
):
    from app.predictor import Predictor

    original_score = Predictor.predict
    entered, resume = threading.Event(), threading.Event()
    captured = 0
    counter_lock = threading.Lock()
    previous = registry.active
    original_runtime = next(iter(previous.models.values()))

    def blocked(self, request):
        nonlocal captured
        with counter_lock:
            captured += 1
            if captured >= 8:
                entered.set()
        assert resume.wait(20)
        return original_score(self, request)

    monkeypatch.setattr(Predictor, "predict", blocked)
    with (
        TestClient(create_app(registry)) as client,
        ThreadPoolExecutor(max_workers=12) as pool,
    ):
        futures = [
            pool.submit(client.post, "/v1/predictions", json=payload())
            for _ in range(8)
        ]
        assert entered.wait(20)
        changed = copy.deepcopy(releases[2])
        changed["release_id"] = "fixture-2"
        for entry in changed["models"]:
            entry["version"] = "2"
        changed["default"]["version"] = "2"
        # Keep the trusted payload root; path in tmp root would deliberately reject traversal.
        path = releases[0] / "release-next.json"
        path.write_text(json.dumps(changed))
        registry.reload(path)
        assert registry.active is not previous
        assert registry.active.release_id == "fixture-2"
        resume.set()
        for future in futures:
            response = future.result(timeout=30)
            assert response.status_code == 200, response.text
            assert response.json()["model"]["version"] == "1"
        assert client.post("/v1/predictions", json=payload()).status_code == 503
        latest = payload(model={"registered_name": "logreg", "version": "2"})
        assert (
            client.post("/v1/predictions", json=latest).json()["model"]["version"]
            == "2"
        )
    # Version forms part of cache key; identical artifacts must not collapse versions.
    assert next(iter(registry.active.models.values())) is not original_runtime


def test_cache_uses_checksum_and_keeps_same_version_objects(
    registry, releases, tmp_path
):
    import shutil

    root, _, original, *_ = releases
    previous = registry.active.models[("logreg", "1")].bundle
    changed = copy.deepcopy(original)
    changed["release_id"] = "metadata-only"
    path = root / "metadata-release.json"
    path.write_text(json.dumps(changed))
    registry.reload(path)
    assert registry.active.models[("logreg", "1")].bundle is previous
    target = tmp_path / "copy"
    shutil.copytree(root, target)
    changed["release_id"] = "changed-bundle"
    entry = next(e for e in changed["models"] if e["registered_name"] == "logreg")
    bundle = target / entry["bundle"]
    metadata = json.loads((bundle / "metadata.json").read_text())
    metadata["thresholds"]["best_business_threshold"] = 0.6
    (bundle / "metadata.json").write_text(json.dumps(metadata))
    (bundle / "thresholds.json").write_text(json.dumps(metadata["thresholds"]))
    checksums = json.loads((bundle / "manifest.json").read_text())
    for name in ["metadata.json", "thresholds.json"]:
        checksums[name] = digest(bundle / name)
    (bundle / "manifest.json").write_text(json.dumps(checksums))
    entry["bundle_checksum"] = digest(bundle / "manifest.json")
    path = target / "changed-release.json"
    path.write_text(json.dumps(changed))
    registry.reload(path)
    assert registry.active.models[("logreg", "1")].bundle is not previous
    with TestClient(create_app(registry)) as client:
        assert (
            client.post("/v1/predictions", json=payload(explain=False)).json()[
                "threshold"
            ]
            == 0.6
        )


def test_same_snapshot_id_cannot_name_different_cohorts(releases, tmp_path):
    import shutil

    root, _, original, *_ = releases
    target = tmp_path / "copy"
    shutil.copytree(root, target)
    changed = copy.deepcopy(original)
    entry = changed["models"][1]
    snapshot = target / entry["snapshot"]
    # Change a raw field excluded from model inputs; model-specific features remain valid.
    application = pd.read_parquet(snapshot / "application.parquet")
    application["CODE_GENDER"] = "CHANGED"
    application.to_parquet(snapshot / "application.parquet")
    view = json.loads((snapshot / "manifest.json").read_text())
    view["checksums"]["application.parquet"] = digest(snapshot / "application.parquet")
    (snapshot / "manifest.json").write_text(json.dumps(view))
    entry["snapshot_checksum"] = digest(snapshot / "manifest.json")
    path = target / "different-cohort.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="cohort"):
        Registry().reload(path)


def test_reload_watcher_and_failed_initial_readiness(releases, tmp_path):
    import time

    # A missing manifest leaves liveness available; atomic replace is observed by the watcher.
    path = releases[0] / "watched-release.json"
    path.unlink(missing_ok=True)
    registry = Registry()
    with TestClient(
        create_app(registry, manifest_path=path, poll_seconds=0.03)
    ) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(releases[2]))
        temporary.replace(path)
        deadline = time.monotonic() + 15
        while registry.active is None and time.monotonic() < deadline:
            time.sleep(0.03)
        assert client.get("/health/ready").status_code == 200
        previous = registry.active
        temporary.write_text("{broken")
        temporary.replace(path)
        time.sleep(0.1)
        assert registry.active is previous
        assert client.get("/health/ready").status_code == 200


@pytest.mark.parametrize("path_kind", ["absolute", "traversal", "symlink"])
def test_release_path_escape_rejected_before_joblib(
    releases, tmp_path, monkeypatch, path_kind
):
    import joblib

    root, _, original, *_ = releases
    changed = copy.deepcopy(original)
    target = tmp_path / "trusted"
    target.mkdir()
    entry = changed["models"][0]
    if path_kind == "absolute":
        entry["bundle"] = str(root / entry["bundle"])
    elif path_kind == "traversal":
        entry["bundle"] = "../elsewhere"
    else:
        (target / "escape").symlink_to(root / entry["bundle"], target_is_directory=True)
        entry["bundle"] = "escape"
    path = target / "release.json"
    path.write_text(json.dumps(changed))

    def forbidden(*args, **kwargs):
        pytest.fail("Untrusted artifact reached joblib deserialization")

    monkeypatch.setattr(joblib, "load", forbidden)
    with pytest.raises(ValueError, match="path|directory"):
        Registry().reload(path)


def test_ui_runtime_metadata(registry):
    with TestClient(create_app(registry)) as client:
        catalog = client.get('/v1/models').json()
        assert catalog['models'][0]['algorithm']
        assert catalog['models'][0]['status_at_release'] == 'included'
        assert 'trained_at' in catalog['models'][0]
        row = client.get('/v1/clients/41').json()
        assert row['categorical_options']['FLAG_OWN_CAR'] == ['N', 'Y']
        assert set(row['categorical_options']) <= set(row['override_fields'])
        assert row['numeric_ranges']['DAYS_BIRTH'] == {'min': None, 'max': 0}
        assert row['numeric_ranges']['AMT_CREDIT'] == {'min': None, 'max': None}
        assert row['derived_features']['DAYS_EMPLOYED_ANOM'] == 0
        assert row['derived_features']['CREDIT_INCOME_RATIO'] == pytest.approx(
            row['application']['AMT_CREDIT'] / row['application']['AMT_INCOME_TOTAL']
        )


def test_exact_client_metadata_with_shared_snapshot_different_vocabularies(registry):
    from dataclasses import replace
    from types import MappingProxyType

    views = dict(registry.active.models)
    original = views[("logreg", "1")]
    builder = copy.deepcopy(original.bundle.builder)
    builder.app_preprocessor.category_mappings["FLAG_OWN_CAR"] = {"N": 0, "B_ONLY": 1}
    views[("logreg", "1")] = replace(original, bundle=replace(original.bundle, builder=builder))
    registry.active = replace(registry.active, models=MappingProxyType(views))
    with TestClient(create_app(registry)) as client:
        a = client.get('/v1/clients/41', params={'snapshot_id':'common-synthetic-cohort','registered_name':'lgbm','version':'1'})
        b = client.get('/v1/clients/41', params={'snapshot_id':'common-synthetic-cohort','registered_name':'logreg','version':'1'})
        assert a.status_code == b.status_code == 200
        assert a.json()['categorical_options']['FLAG_OWN_CAR'] == ['N','Y']
        assert b.json()['categorical_options']['FLAG_OWN_CAR'] == ['B_ONLY','N']
        assert b.json()['model'] == {'registered_name':'logreg','version':'1'}
        assert b.json()['snapshot_id'] == a.json()['snapshot_id']


@pytest.mark.parametrize('params,code', [
    ({'registered_name':'lgbm'},422),
    ({'version':'1'},422),
    ({'registered_name':'lgbm','version':'champion'},422),
    ({'registered_name':'lgbm','version':'999'},404),
    ({'registered_name':'lgbm','version':'1','snapshot_id':'wrong'},409),
])
def test_client_metadata_rejects_invalid_exact_ref(registry, params, code):
    with TestClient(create_app(registry)) as client:
        assert client.get('/v1/clients/41', params=params).status_code == code
