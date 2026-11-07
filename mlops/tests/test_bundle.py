import hashlib
import json

import joblib
import mlflow
import numpy as np
import pytest

from src.config import load_params
from src.features.runtime import FeatureBuilder
from src.models.bundle import export_bundle, validate_bundle
from src.models.train import MODEL_REGISTRY
from tests.test_feature_runtime import relational_tables as relational_tables
from tests.test_feature_runtime import tables as tables


@pytest.fixture
def source(tmp_path, tables):
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))
    X = builder.transform(tables, np.array([1, 2])).astype(float)
    selected = list(X.columns[:2])
    state = tmp_path / "state"
    state.mkdir()
    joblib.dump(builder, state / "feature_builder.joblib")
    (state / "selected_features.json").write_text(json.dumps(selected))
    (state / "preparation_fingerprint.txt").write_text("fixture-data")
    X = X[selected]
    X.to_parquet(state / "shap_background.parquet")
    return state, X


def publish(state, wrapper):
    joblib.dump(wrapper, state / "model.joblib")
    with mlflow.start_run() as run:
        mlflow.log_metrics({"holdout_roc_auc": 0.75, "holdout_fairness_min_di": 0.9})
        mlflow.log_dict({"best_business_threshold": 0.4}, "inference/thresholds.json")
        mlflow.log_artifacts(str(state), "inference_state")
    return run.info.run_id


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_wrapper_roundtrip(name, source, tmp_path, tables):
    state, X = source
    kwargs = {"random_state": 42, "n_estimators": 3, "n_jobs": 1}
    if name == "catboost":
        kwargs = {"iterations": 3, "thread_count": 1, "verbose": False, "random_seed": 42}
    wrapper = MODEL_REGISTRY[name](params=kwargs).fit(X, np.array([0, 1]))
    run_id = publish(state, wrapper)
    out = export_bundle(
        run_id, tmp_path / "bundle", {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}}
    )
    metadata = validate_bundle(out)
    restored = joblib.load(out / "model.joblib")
    builder = joblib.load(out / "feature_builder.joblib")
    raw_features = builder.transform(tables, np.array([1, 2]))[list(X.columns)].astype(float)
    np.testing.assert_allclose(wrapper.predict_proba(X), restored.predict_proba(raw_features), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(wrapper.predict_proba(X), restored.predict_proba(X), rtol=1e-7, atol=1e-8)
    (np.testing.assert_allclose(wrapper.predict_proba(X), restored.predict_proba(X[X.columns[::-1]])),)
    assert metadata["provenance"]["run_id"] == run_id
    assert metadata["metrics"] and metadata["thresholds"]
    # Existing output paths must be refreshed rather than skipped.
    export_bundle(run_id, out, {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}})
    (out / "thresholds.json").unlink()
    with pytest.raises(ValueError):
        validate_bundle(out)


def test_corruption_and_incomplete_preprocessing(source, tmp_path):
    state, X = source
    wrapper = MODEL_REGISTRY["logreg"]().fit(X, np.array([0, 1]))
    run_id = publish(state, wrapper)
    out = export_bundle(
        run_id, tmp_path / "bundle", {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}}
    )
    (out / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        validate_bundle(out)
    builder = FeatureBuilder(base=True)
    joblib.dump(builder, state / "feature_builder.joblib")
    run_id = publish(state, wrapper)
    with pytest.raises(ValueError, match="preprocessing"):
        export_bundle(
            run_id, tmp_path / "incomplete", {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}}
        )


def test_missing_threshold_source_fails(source, tmp_path):
    state, X = source
    with mlflow.start_run() as run:
        mlflow.log_artifacts(str(state), "inference_state")
    with pytest.raises(Exception):
        export_bundle(
            run.info.run_id,
            tmp_path / "missing",
            {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}},
        )


def test_reordered_schema_rejected_even_with_valid_checksum(source, tmp_path):
    state, X = source
    wrapper = MODEL_REGISTRY["logreg"]().fit(X, np.array([0, 1]))
    run_id = publish(state, wrapper)
    out = export_bundle(
        run_id, tmp_path / "bundle", {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}}
    )
    schema = out / "schema.json"
    schema.write_text(json.dumps(json.loads(schema.read_text())[::-1]))
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["schema.json"] = hashlib.sha256(schema.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="ordered feature schema"):
        validate_bundle(out)


def test_relational_preprocessing_canonical_state(relational_tables):
    from src.models.bundle import _preprocessing

    builder = FeatureBuilder().fit(relational_tables, np.array([1, 2]))
    first = _preprocessing(builder)
    assert first["fitted_state"]
    assert first == _preprocessing(builder)
    del builder.side["bureau"].encoder
    with pytest.raises(ValueError, match="preprocessing"):
        _preprocessing(builder)


def test_undefined_ancillary_metric_is_explicit_null(source, tmp_path):
    state, X = source
    wrapper = MODEL_REGISTRY["logreg"]().fit(X, np.array([0, 1]))
    run_id = publish(state, wrapper)
    from mlflow.tracking import MlflowClient

    MlflowClient().log_metric(run_id, "holdout_fairness_age_di_ratio", float("nan"))
    out = export_bundle(run_id, tmp_path / "bundle",
                        {**load_params(), "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}})
    assert validate_bundle(out)["metrics"]["holdout_fairness_age_di_ratio"] is None
