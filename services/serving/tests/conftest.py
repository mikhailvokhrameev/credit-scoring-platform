import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from src.config import load_params
from src.features.export_demo import export_demo_snapshot
from src.features.runtime import FeatureBuilder
from src.models.bundle import export_bundle, record_training_config
from src.models.train import MODEL_REGISTRY


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def releases(tmp_path_factory):
    from unittest.mock import patch

    root = tmp_path_factory.mktemp("releases")
    params = load_params(Path(__file__).resolve().parents[3] / "mlops/params.yaml")
    holdout = root / "holdout.json"
    holdout.write_text("[99999]")
    params["demo"]["holdout_ids"] = str(holdout)
    mlflow.set_tracking_uri(f"sqlite:///{root}/tracking.db")
    experiment_id = mlflow.create_experiment(
        "serving-fixture", artifact_location=(root / "mlflow-artifacts").as_uri()
    )
    mlflow.set_experiment(experiment_id=experiment_id)
    rng = np.random.default_rng(params["seed"])
    n = 44
    application = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": np.tile([0, 1], n // 2),
            "CODE_GENDER": ["F", "M"] * (n // 2),
            "NAME_CONTRACT_TYPE": ["Cash"] * n,
            "AMT_CREDIT": rng.uniform(50, 400, n),
            "AMT_ANNUITY": rng.uniform(5, 30, n),
            "AMT_INCOME_TOTAL": rng.uniform(100, 500, n),
            "AMT_GOODS_PRICE": rng.uniform(50, 400, n),
            "DAYS_BIRTH": -rng.integers(8000, 20000, n),
            "DAYS_EMPLOYED": -rng.integers(100, 4000, n),
            "OWN_CAR_AGE": rng.uniform(0, 10, n),
            "DAYS_LAST_PHONE_CHANGE": -rng.integers(100, 1000, n),
            "EXT_SOURCE_1": rng.uniform(0.1, 0.9, n),
            "EXT_SOURCE_2": rng.uniform(0.1, 0.9, n),
            "EXT_SOURCE_3": rng.uniform(0.1, 0.9, n),
            "CNT_FAM_MEMBERS": [2.0] * n,
            "FLAG_OWN_CAR": ["Y", "N"] * (n // 2),
            "FLAG_OWN_REALTY": ["Y"] * n,
            "NAME_EDUCATION_TYPE": ["Higher education"] * n,
            "NAME_INCOME_TYPE": ["Working"] * n,
            "NAME_FAMILY_STATUS": ["Married"] * n,
        }
    )
    tables = {
        "application_train": application.iloc[:40],
        "application_test": application.iloc[40:].drop(columns="TARGET"),
    }
    with patch("src.features.runtime.load_params", return_value=params):
        builder = FeatureBuilder(base=True).fit(tables, np.arange(1, 41))
    X = builder.transform(tables, np.arange(1, 41))
    # Include monetary dependencies and all scenario features; categorical features are fitted numeric codes.
    state = root / "state"
    state.mkdir()
    joblib.dump(builder, state / "feature_builder.joblib")
    (state / "selected_features.json").write_text(json.dumps(list(X)))
    (state / "preparation_fingerprint.txt").write_text("synthetic-training-only")
    X.to_parquet(state / "shap_background.parquet")
    entries = []
    models = {}
    for name, cls in MODEL_REGISTRY.items():
        kwargs = {"random_state": params["seed"], "n_estimators": 4, "n_jobs": 1}
        if name == "catboost":
            kwargs = {
                "iterations": 4,
                "thread_count": 1,
                "verbose": False,
                "random_seed": params["seed"],
            }
        model = cls(params=kwargs).fit(X, application.iloc[:40].TARGET.to_numpy())
        models[name] = model
        joblib.dump(model, state / "model.joblib")
        with mlflow.start_run() as run:
            record_training_config(params)
            mlflow.log_metrics(
                {"holdout_roc_auc": 0.75, "holdout_fairness_min_di": 0.9}
            )
            mlflow.log_dict(
                {"best_business_threshold": 0.4}, "inference/thresholds.json"
            )
            mlflow.log_artifacts(str(state), "inference_state")
        bundle = export_bundle(
            run.info.run_id,
            root / name / "bundle",
            {**params, "mlflow": {"tracking_uri": mlflow.get_tracking_uri()}},
        )
        with patch("src.features.export_demo.load_params", return_value=params):
            snapshot = export_demo_snapshot(bundle, tables, root / name / "snapshot")
        entries.append(
            {
                "registered_name": name,
                "version": "1",
                "run_id": run.info.run_id,
                "bundle": f"{name}/bundle",
                "bundle_checksum": digest(bundle / "manifest.json"),
                "snapshot": f"{name}/snapshot",
                "snapshot_checksum": digest(snapshot / "manifest.json"),
                "snapshot_id": "common-synthetic-cohort",
            }
        )
    manifest = {
        "release_version": 1,
        "release_id": "fixture-1",
        "models": entries,
        "default": {"registered_name": "logreg", "version": "1"},
    }
    path = root / "release.json"
    path.write_text(json.dumps(manifest))
    return root, path, manifest, models, builder, tables
