import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.export_demo import export_demo_snapshot
from src.features.runtime import FeatureBuilder
from src.features.scenarios import apply_overrides, build_scenario_features
from src.models.bundle import export_bundle
from src.models.train import MODEL_REGISTRY
from tests.test_bundle import publish
from tests.test_bundle import source as source
from tests.test_feature_runtime import relational_tables as relational_tables
from tests.test_feature_runtime import tables as tables

FIELDS = {
    "AMT_CREDIT": 400.0,
    "AMT_ANNUITY": 35.0,
    "AMT_GOODS_PRICE": 450.0,
    "AMT_INCOME_TOTAL": 900.0,
    "DAYS_BIRTH": -14600.0,
    "DAYS_EMPLOYED": -3650.0,
    "CNT_FAM_MEMBERS": 4.0,
    "EXT_SOURCE_1": 0.8,
    "EXT_SOURCE_2": 0.9,
    "EXT_SOURCE_3": 0.6,
    "FLAG_OWN_CAR": "Y",
    "FLAG_OWN_REALTY": "N",
    "NAME_FAMILY_STATUS": "Married",
    "NAME_EDUCATION_TYPE": "Higher education",
    "NAME_INCOME_TYPE": "Working",
}


@pytest.fixture
def scenario(tables):
    app = pd.concat(list(tables.values()), ignore_index=True)
    for key, value in FIELDS.items():
        if key not in app:
            app[key] = "original" if isinstance(value, str) else 2.0
    builder = FeatureBuilder(base=True).fit({"application": app}, np.array([1, 2]))
    return app.drop(columns="TARGET"), builder


@pytest.mark.parametrize("key,value", FIELDS.items())
def test_every_panel_field(key, value, scenario):
    app, builder = scenario
    changed = apply_overrides(app, {key: value}, builder)
    assert (changed[key] == value).all()
    pd.testing.assert_frame_equal(app.drop(columns=key), changed.drop(columns=key))
    expected = builder.transform_application(changed, pd.DataFrame(columns=["SK_ID_CURR"]))
    pd.testing.assert_frame_equal(
        build_scenario_features(app, {key: value}, builder, pd.DataFrame(columns=["SK_ID_CURR"])), expected
    )


def test_parity_null_unknown_and_no_credit_scaling(scenario):
    app, builder = scenario
    pd.testing.assert_frame_equal(app, apply_overrides(app, {}, builder))
    changed = apply_overrides(app, {"AMT_CREDIT": 0, "AMT_INCOME_TOTAL": None}, builder)
    assert changed.AMT_INCOME_TOTAL.isna().all()
    pd.testing.assert_series_equal(changed.AMT_ANNUITY, app.AMT_ANNUITY)
    pd.testing.assert_series_equal(changed.AMT_GOODS_PRICE, app.AMT_GOODS_PRICE)
    features = build_scenario_features(changed, {}, builder, pd.DataFrame(columns=["SK_ID_CURR"]))
    assert features.CREDIT_TERM.isna().all()
    assert not np.isinf(features.to_numpy()).any()
    with pytest.raises(ValueError, match="Unknown"):
        apply_overrides(app, {"TARGET": 1}, builder)
    changed = build_scenario_features(app, {"NAME_INCOME_TYPE": "novel"}, builder, pd.DataFrame(columns=["SK_ID_CURR"]))
    assert (changed.NAME_INCOME_TYPE == len(builder.app_preprocessor.category_mappings["NAME_INCOME_TYPE"])).all()


def test_snapshot_identity_determinism_and_leakage(source, tables, tmp_path, monkeypatch):
    import mlflow

    import src.features.export_demo as demo

    monkeypatch.setattr(demo, "ROOT", tmp_path)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/holdout_ids.json").write_text("[99]")
    state, X = source
    wrapper = MODEL_REGISTRY["logreg"]().fit(X, np.array([0, 1]))
    run = publish(state, wrapper)
    bundle = export_bundle(run, tmp_path / "bundle", {"mlflow": {"tracking_uri": mlflow.get_tracking_uri()}})
    tables["application_test"] = tables["application_test"].drop(columns="TARGET")
    tables["application_test"] = pd.concat([tables["application_test"]] * 3, ignore_index=True)
    tables["application_test"]["SK_ID_CURR"] = [5, 3, 4]
    first = export_demo_snapshot(bundle, tables, tmp_path / "first")
    tables["application_test"] = tables["application_test"].iloc[::-1]
    second = export_demo_snapshot(bundle, tables, tmp_path / "second")
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["feature_set_id"] == json.loads((bundle / "metadata.json").read_text())["feature_set_id"]
    raw = pd.read_parquet(first / "application.parquet")
    assert raw.SK_ID_CURR.tolist() == [3, 4, 5]
    assert "TARGET" not in raw
    builder = joblib.load(bundle / "feature_builder.joblib")
    actual = build_scenario_features(raw, {}, builder, pd.read_parquet(first / "history.parquet"))
    expected = pd.read_parquet(first / "features.parquet")
    pd.testing.assert_frame_equal(actual[expected.columns].astype(expected.dtypes.to_dict()), expected)
    for name, digest in manifest["checksums"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    tables["application_test"]["TARGET"] = 0
    with pytest.raises(ValueError, match="TARGET"):
        export_demo_snapshot(bundle, tables, tmp_path / "bad")


def test_snapshot_exports_relational_history(source, relational_tables, tmp_path, monkeypatch):
    import mlflow

    import src.features.export_demo as demo
    from src.features.snapshot import validate_snapshot

    state, _ = source
    builder = FeatureBuilder().fit(relational_tables, np.array([1, 2]))
    X = builder.transform(relational_tables, np.array([1, 2])).astype(float).iloc[:, :2]
    joblib.dump(builder, state / "feature_builder.joblib")
    (state / "selected_features.json").write_text(json.dumps(list(X.columns)))
    X.to_parquet(state / "shap_background.parquet")
    run = publish(state, MODEL_REGISTRY["logreg"]().fit(X, np.array([0, 1])))
    bundle = export_bundle(run, tmp_path / "bundle", {"mlflow": {"tracking_uri": mlflow.get_tracking_uri()}})
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    (tmp_path / "holdout.json").write_text("[99]")
    relational_tables["application_test"] = relational_tables["application_test"].drop(columns="TARGET")
    output = export_demo_snapshot(bundle, relational_tables, tmp_path / "snapshot",
                                  demo_config={"holdout_ids": "holdout.json", "max_clients": 10})
    metadata = json.loads((bundle / "metadata.json").read_text())
    schema = json.loads((bundle / "schema.json").read_text())
    validate_snapshot(output, metadata, schema, builder)
    assert "SK_ID_CURR" in pd.read_parquet(output / "history.parquet").columns


def test_history_frozen_and_years_contract(relational_tables):
    builder = FeatureBuilder().fit(relational_tables, np.array([1, 2]))
    app = builder._application(relational_tables).drop(columns="TARGET")
    history = builder.history_features(relational_tables)
    original = history.copy(deep=True)
    result = build_scenario_features(app, {"DAYS_BIRTH": -40 * 365, "DAYS_EMPLOYED": -10 * 365}, builder, history)
    baseline = builder.transform_application(app, history)
    pd.testing.assert_frame_equal(history, original)
    history_columns = [
        c
        for c in baseline
        if c not in FeatureBuilder(base=True).fit(relational_tables, np.array([1, 2])).output_columns
    ]
    assert history_columns
    pd.testing.assert_frame_equal(result[history_columns], baseline[history_columns])
    assert (result.DAYS_BIRTH == 40 * 365).all()
    assert (result.DAYS_EMPLOYED_PERCENT == -0.25).all()


def test_zero_denominators_are_missing(scenario):
    app, builder = scenario
    result = build_scenario_features(
        app,
        {"AMT_INCOME_TOTAL": 0, "AMT_ANNUITY": 0, "AMT_GOODS_PRICE": 0},
        builder,
        pd.DataFrame(columns=["SK_ID_CURR"]),
    )
    assert result[["CREDIT_INCOME_RATIO", "CREDIT_ANNUITY_RATIO", "CREDIT_GOODS_RATIO"]].isna().all().all()


def test_holdout_and_train_overlap_rejected(source, tables, tmp_path, monkeypatch):
    import mlflow

    import src.features.export_demo as demo

    state, X = source
    run = publish(state, MODEL_REGISTRY["logreg"]().fit(X, np.array([0, 1])))
    bundle = export_bundle(run, tmp_path / "bundle", {"mlflow": {"tracking_uri": mlflow.get_tracking_uri()}})
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/holdout_ids.json").write_text("[3]")
    tables["application_test"] = tables["application_test"].drop(columns="TARGET")
    with pytest.raises(ValueError, match="holdout"):
        export_demo_snapshot(bundle, tables, tmp_path / "bad")
    tables["application_test"]["SK_ID_CURR"] = 1
    with pytest.raises(ValueError, match="overlap"):
        export_demo_snapshot(bundle, tables, tmp_path / "bad")


def test_snapshot_honors_resolved_demo_config(source, tables, tmp_path, monkeypatch):
    import mlflow

    import src.features.export_demo as demo

    state, X = source
    wrapper = MODEL_REGISTRY['logreg']().fit(X, np.array([0, 1]))
    run = publish(state, wrapper)
    bundle = export_bundle(run, tmp_path / 'bundle', {'mlflow': {'tracking_uri': mlflow.get_tracking_uri()}})
    holdout = tmp_path / 'custom-holdout.json'
    holdout.write_text('[99]')
    tables['application_test'] = tables['application_test'].drop(columns='TARGET')
    tables['application_test'] = pd.concat([tables['application_test']] * 3, ignore_index=True)
    tables['application_test']['SK_ID_CURR'] = [5, 3, 4]
    # A passed resolved config must not consult defaults, including its holdout path.
    monkeypatch.setattr(demo, 'load_params', lambda: pytest.fail('Default config consulted'))
    output = export_demo_snapshot(
        bundle, tables, tmp_path / 'custom', demo_config={'max_clients': 1, 'holdout_ids': str(holdout)}
    )
    assert pd.read_parquet(output / 'application.parquet').SK_ID_CURR.tolist() == [3]
