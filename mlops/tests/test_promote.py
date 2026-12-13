import json
import logging
import math
import sys
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR
from mlflow.tracking import MlflowClient

from src.features.runtime import FeatureBuilder
from src.models import promote as promote_module
from src.models.bundle import export_bundle, record_training_config
from src.models.logreg_model import LogRegModel
from src.models.promote import promote
from tests.test_feature_runtime import tables

NAME = "credit_scoring_xgb"
PARAMS = {
    "mlflow": {},  # set per test from the isolated tracking URI
    "fairness": {"di_min": 0.8},
    "gate": {"auc_epsilon": 0.005},
}


@pytest.fixture
def params():
    return {**PARAMS, "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}}


@pytest.fixture
def client(params):
    return MlflowClient(params["mlflow"]["tracking_uri"])


def _register(client: MlflowClient, auc: float, min_di: float | None, alias: str | None = None, *, age_eo=0.1) -> str:
    """Create a run with holdout metrics, register it as a new model version, optionally alias it."""
    metrics = {}
    if auc is not None:
        metrics["holdout_roc_auc"] = auc
    if min_di is not None:
        metrics["holdout_fairness_min_di"] = min_di
        metrics["holdout_fairness_gender_di_ratio"] = min_di
        metrics["holdout_fairness_gender_eo_gap"] = 0.1
        metrics["holdout_fairness_age_di_ratio"] = min_di
        if age_eo is not None:
            metrics["holdout_fairness_age_eo_gap"] = age_eo
    with mlflow.start_run() as run:
        mlflow.log_metrics(metrics)
        if metrics and all(math.isfinite(v) for v in metrics.values()):
            with tempfile.TemporaryDirectory() as temporary:
                state = Path(temporary) / "state"
                state.mkdir()
                inputs = tables.__wrapped__()
                builder = FeatureBuilder(base=True).fit(inputs, np.array([1, 2]))
                record_training_config(builder.params)
                X = builder.transform(inputs, np.array([1, 2])).iloc[:, :2].astype(float)
                wrapper = LogRegModel().fit(X, np.array([0, 1]))
                joblib.dump(builder, state / "feature_builder.joblib")
                joblib.dump(wrapper, state / "model.joblib")
                (state / "selected_features.json").write_text(json.dumps(list(X.columns)))
                (state / "preparation_fingerprint.txt").write_text("fixture")
                X.to_parquet(state / "shap_background.parquet")
                mlflow.log_artifacts(str(state), "inference_state")
                mlflow.log_dict({"best_business_threshold": 0.5}, "inference/thresholds.json")
                export_bundle(
                    run.info.run_id, Path(temporary) / "bundle", {"mlflow": {"tracking_uri": mlflow.get_tracking_uri()}}
                )
    try:
        client.create_registered_model(NAME)
    except mlflow.exceptions.MlflowException:
        pass  # already registered by an earlier version
    version = client.create_model_version(NAME, source=f"runs:/{run.info.run_id}/model", run_id=run.info.run_id)
    if alias:
        client.set_registered_model_alias(NAME, alias, version.version)
    return str(version.version)


def _champion(client: MlflowClient) -> str | None:
    try:
        return str(client.get_model_version_by_alias(NAME, "champion").version)
    except mlflow.exceptions.MlflowException:
        return None


def test_first_challenger_becomes_champion(client, params):
    v = _register(client, auc=0.75, min_di=0.9, alias="challenger")
    assert promote(NAME, params, client) is True
    assert _champion(client) == v


def test_approval_is_bound_to_each_version_after_challenger_changes(client, params):
    from src.models.release import approved_versions

    first = _register(client, auc=0.75, min_di=0.9, alias="challenger")
    assert promote(NAME, params, client)
    second = _register(client, auc=0.76, min_di=0.9, alias="challenger")
    assert promote(NAME, params, client)
    rejected = _register(client, auc=0.5, min_di=0.9, alias="challenger")
    assert not promote(NAME, params, client)
    selected = approved_versions(client, [(NAME, first), (NAME, second)])
    assert [(item['registered_name'], item['version']) for item in selected] == [(NAME, first), (NAME, second)]
    with pytest.raises(ValueError, match='No valid approval'):
        approved_versions(client, [(NAME, rejected)])

    version = client.get_model_version(NAME, first)
    legacy_approval = json.loads(version.tags[promote_module.APPROVAL_TAG])
    del legacy_approval["policy"]
    client.set_model_version_tag(NAME, first, promote_module.APPROVAL_TAG, json.dumps(legacy_approval))
    with pytest.raises(ValueError, match='No valid approval'):
        approved_versions(client, [(NAME, first)])


def test_worse_challenger_rejected(client, params, caplog):
    champion = _register(client, auc=0.78, min_di=0.9, alias="champion")
    _register(client, auc=0.77, min_di=0.9, alias="challenger")
    with caplog.at_level(logging.WARNING):
        assert promote(NAME, params, client) is False
    assert _champion(client) == champion
    assert "AUC" in caplog.text


def test_unfair_challenger_rejected(client, params):
    champion = _register(client, auc=0.75, min_di=0.9, alias="champion")
    _register(client, auc=0.80, min_di=0.6, alias="challenger")
    assert promote(NAME, params, client) is False
    assert _champion(client) == champion


def test_challenger_within_epsilon_promoted(client, params):
    _register(client, auc=0.780, min_di=0.9, alias="champion")
    v = _register(client, auc=0.776, min_di=0.9, alias="challenger")
    assert promote(NAME, params, client) is True
    assert _champion(client) == v


def test_unfair_challenger_without_champion_rejected(client, params):
    _register(client, auc=0.80, min_di=0.6, alias="challenger")
    assert promote(NAME, params, client) is False
    assert _champion(client) is None


def test_unexpected_registry_error_propagates(client, params, monkeypatch):
    _register(client, auc=0.80, min_di=0.9, alias="challenger")
    real = client.get_model_version_by_alias

    def flaky(name, alias):
        if alias == "champion":
            raise MlflowException("registry down", error_code=INTERNAL_ERROR)
        return real(name, alias)

    monkeypatch.setattr(client, "get_model_version_by_alias", flaky)
    with pytest.raises(MlflowException, match="registry down"):
        promote(NAME, params, client)
    assert _champion(MlflowClient(params["mlflow"]["tracking_uri"])) is None  # unpatched client


def test_nan_min_di_fails_closed(client, params, caplog):
    _register(client, auc=0.80, min_di=float("nan"), alias="challenger")
    with caplog.at_level(logging.WARNING):
        assert promote(NAME, params, client) is False
    assert _champion(client) is None
    assert "holdout_fairness_min_di" in caplog.text


def test_missing_age_evidence_fails_closed(client, params):
    _register(client, auc=0.80, min_di=0.9, alias="challenger", age_eo=None)
    assert promote(NAME, params, client) is False
    assert _champion(client) is None


def test_missing_auc_fails_closed(client, params, caplog):
    _register(client, auc=None, min_di=0.9, alias="challenger")
    with caplog.at_level(logging.WARNING):
        assert promote(NAME, params, client) is False
    assert "holdout_roc_auc" in caplog.text


def test_non_finite_champion_auc_fails_closed(client, params):
    champion = _register(client, auc=float("nan"), min_di=0.9, alias="champion")
    _register(client, auc=0.80, min_di=0.9, alias="challenger")
    assert promote(NAME, params, client) is False
    assert _champion(client) == champion


def test_no_challenger_returns_false(client, params, caplog):
    _register(client, auc=0.8, min_di=0.9)
    with caplog.at_level(logging.WARNING):
        assert promote(NAME, params, client) is False
    assert "challenger" in caplog.text


def test_challenger_already_champion_is_noop(client, params):
    v = _register(client, auc=0.8, min_di=0.9, alias="challenger")
    client.set_registered_model_alias(NAME, "champion", v)
    assert promote(NAME, params, client) is True
    assert _champion(client) == v


def test_default_client_uses_tracking_uri_from_params(client, params):
    v = _register(client, auc=0.75, min_di=0.9, alias="challenger")
    assert promote(NAME, params) is True
    assert _champion(client) == v


@pytest.mark.parametrize("min_di, expected_code", [(0.9, None), (0.5, 1)])
def test_cli_exit_code(client, params, monkeypatch, min_di, expected_code):
    _register(client, auc=0.75, min_di=min_di, alias="challenger")
    monkeypatch.setattr(promote_module, "load_params", lambda path=None: params)
    monkeypatch.setattr(sys, "argv", ["promote", "--model", "xgb"])
    if expected_code is None:
        promote_module.main()  # exit code 0: returns normally
        assert _champion(client) == "1"
    else:
        with pytest.raises(SystemExit) as exc:
            promote_module.main()
        assert exc.value.code == expected_code
        assert _champion(client) is None


def test_cli_base_uses_base_registered_name(client, params, monkeypatch):
    seen = {}
    monkeypatch.setattr(promote_module, "load_params", lambda path=None: params)
    monkeypatch.setattr(promote_module, "promote", lambda name, p, c=None: seen.setdefault("name", name) and True)
    monkeypatch.setattr(sys, "argv", ["promote", "--model", "lgbm", "--base"])
    promote_module.main()
    assert seen["name"] == "credit_scoring_lgbm_base"


def test_invalid_bundle_preserves_champion(client, params):
    champion = _register(client, 0.75, 0.9, "champion")
    _register(client, 0.80, 0.9, "challenger")
    challenger = client.get_model_version_by_alias(NAME, "challenger")
    with tempfile.TemporaryDirectory() as temporary:
        broken = Path(temporary) / "thresholds.json"
        broken.write_text("{}")
        client.log_artifact(challenger.run_id, str(broken), "bundle")
    assert promote(NAME, params, client) is False
    assert _champion(client) == champion


def test_unfitted_pipeline_with_fresh_checksum_preserves_champion(client, params, caplog):
    import hashlib

    from sklearn.impute import SimpleImputer

    champion = _register(client, .75, .9, "champion")
    _register(client, .80, .9, "challenger")
    candidate = client.get_model_version_by_alias(NAME, "challenger")
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(client.download_artifacts(candidate.run_id, "bundle", temporary))
        wrapper = joblib.load(bundle / "model.joblib")
        wrapper.model.steps[0] = ("imputer", SimpleImputer())
        joblib.dump(wrapper, bundle / "model.joblib")
        manifest = json.loads((bundle / "manifest.json").read_text())
        manifest["model.joblib"] = hashlib.sha256((bundle / "model.joblib").read_bytes()).hexdigest()
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        client.log_artifacts(candidate.run_id, str(bundle), "bundle")
    with caplog.at_level(logging.WARNING):
        assert promote(NAME, params, client) is False
    assert "fitted LogReg component" in caplog.text
    assert _champion(client) == champion
