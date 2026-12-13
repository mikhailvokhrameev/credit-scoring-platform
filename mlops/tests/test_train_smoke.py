import json

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.config import load_params
from src.models.logreg_model import LogRegModel
from src.models.train import run_training

pytestmark = pytest.mark.smoke


def smoke_params(tmp_path) -> dict:
    p = load_params()
    p["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path}/mlflow.db"
    p["cv"]["n_splits"] = 3
    return p


def test_run_training_logreg_smoke(synthetic_data_dir, tmp_path):
    p = smoke_params(tmp_path)
    p["fairness"]["min_group_size"] = 10  # The synthetic holdout has only 100 applicants.
    m = run_training("logreg", p, data_dir=synthetic_data_dir, artifact_dir=tmp_path / "art", trials=0,
                     isolated=True, dvc_outputs=True)

    assert m["holdout_roc_auc"] >= p["gate"]["fixture_auc_min"]
    assert {"final_oof_roc_auc", "final_oof_business_loss", "holdout_business_loss"} <= m.keys()
    assert "holdout_brier" in m
    assert "psi_score" in m
    assert 0.0 <= m["holdout_fairness_min_di"] <= 1.0
    assert {"holdout_fairness_gender_di_ratio", "holdout_fairness_gender_eo_gap",
            "holdout_fairness_age_di_ratio", "holdout_fairness_age_eo_gap"} <= m.keys()
    saved = json.loads((tmp_path / "art/logreg_model/metrics.json").read_text())
    assert saved["holdout_roc_auc"] == m["holdout_roc_auc"]
    assert (tmp_path / "art/logreg_model/model.joblib").exists()
    import joblib
    bundle = tmp_path / 'art/logreg_model'
    model = joblib.load(bundle / 'model.joblib')
    builder = joblib.load(bundle / 'feature_builder.joblib')
    selected = json.loads((bundle / 'selected_features.json').read_text())
    assert model.features_ == selected
    assert set(selected) <= set(builder.output_columns)
    assert (bundle / 'feature_importance.csv').exists()

    client = MlflowClient(p["mlflow"]["tracking_uri"])
    v = client.get_model_version_by_alias("credit_scoring_logreg", "challenger")
    assert v is not None
    run = client.get_run(v.run_id)
    assert run.data.tags["guardrails"] == "brier,fairness"
    from src.models.bundle import validate_bundle
    metadata = validate_bundle(tmp_path / "art/logreg_model/bundle")
    assert metadata["provenance"]["config"] == p
    assert metadata["provenance"]["training_params"]["training_config_sha256"]
    assert metadata["provenance"]["run_id"] == v.run_id
    assert (tmp_path / "art/runs" / v.run_id / "logreg_model/bundle/metadata.json").exists()
    artifacts = {a.path for a in client.list_artifacts(v.run_id, "guardrails")}
    assert {"guardrails/fairness_gender.csv", "guardrails/fairness_age.csv",
            "guardrails/reliability.csv", "guardrails/reliability.png"} <= artifacts


def test_run_training_base_flag(synthetic_data_dir, tmp_path):
    import shutil
    shutil.copytree(synthetic_data_dir / "processed", synthetic_data_dir / "processed_base")
    p = smoke_params(tmp_path)
    m = run_training(
        "logreg", p, data_dir=synthetic_data_dir, artifact_dir=tmp_path / "art", trials=0, base=True
    )
    assert "holdout_roc_auc" in m
    assert (tmp_path / "art/logreg_base_model/metrics.json").exists()
    client = MlflowClient(p["mlflow"]["tracking_uri"])
    assert client.get_model_version_by_alias("credit_scoring_logreg_base", "challenger") is not None


def test_run_training_requires_holdout(synthetic_data_dir, tmp_path):
    (synthetic_data_dir / "processed/holdout_features.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="dvc repro"):
        run_training("logreg", load_params(), data_dir=synthetic_data_dir, artifact_dir=tmp_path, trials=0)


def test_run_training_rejects_overlapping_holdout(synthetic_data_dir, tmp_path):
    processed = synthetic_data_dir / "processed"
    train = pd.read_parquet(processed / "train_features.parquet")
    holdout = pd.read_parquet(processed / "holdout_features.parquet")
    holdout.loc[holdout.index[0], "SK_ID_CURR"] = train["SK_ID_CURR"].iloc[0]
    holdout.to_parquet(processed / "holdout_features.parquet", index=False)
    (processed / "holdout_ids.json").write_text(json.dumps([int(i) for i in holdout["SK_ID_CURR"]]))
    with pytest.raises(ValueError, match="overlap"):
        run_training(
            "logreg", smoke_params(tmp_path), data_dir=synthetic_data_dir,
            artifact_dir=tmp_path / "art", trials=0,
        )


def test_holdout_predicted_once(synthetic_data_dir, tmp_path, monkeypatch):
    processed = synthetic_data_dir / "processed"
    holdout = pd.read_parquet(processed / "holdout_features.parquet")
    original = LogRegModel.predict_proba
    holdout_calls = []

    def counting(self, X):
        if set(X.index) == set(holdout.SK_ID_CURR):
            holdout_calls.append(len(X))
        return original(self, X)

    from src.features import folds
    from src.features.runtime import FeatureBuilder
    from src.models import train as training
    allowed = set(pd.read_parquet(processed / 'train_features.parquet').SK_ID_CURR)
    fit_calls = []
    original_builder_fit = FeatureBuilder.fit
    original_model_fit = LogRegModel.fit
    original_selection = training.select_features_ridge

    def builder_fit(self, tables, ids):
        fit_calls.append(set(ids))
        return original_builder_fit(self, tables, ids)

    def model_fit(self, X, y, **kwargs):
        fit_calls.append(set(X.index))
        return original_model_fit(self, X, y, **kwargs)

    def selection(X, y, top_n):
        fit_calls.append(set(X.index))
        return original_selection(X, y, top_n)

    monkeypatch.setattr(FeatureBuilder, 'fit', builder_fit)
    monkeypatch.setattr(LogRegModel, 'fit', model_fit)
    monkeypatch.setattr(training, 'select_features_ridge', selection)
    monkeypatch.setattr(folds, 'select_features_ridge', selection)
    monkeypatch.setattr(LogRegModel, "predict_proba", counting)
    run_training(
        "logreg", smoke_params(tmp_path), data_dir=synthetic_data_dir,
        artifact_dir=tmp_path / "art", trials=0,
    )
    assert len(holdout_calls) == 1
    assert fit_calls and all(ids <= allowed for ids in fit_calls)
