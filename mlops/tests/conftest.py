"""Shared pytest fixtures: synthetic credit-scoring data, no Kaggle files needed."""
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

TARGET_RATE = 0.2
HOLDOUT_FRACTION = 0.2
NON_FEATURE_COLUMNS = ("SK_ID_CURR", "TARGET")
PROTECTED_COLUMNS = ("CODE_GENDER",)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def synthetic_df(n: int = 500, seed: int = 0, *, age_weight: float = 0.3) -> pd.DataFrame:
    """Synthetic application table with a learnable TARGET signal.

    TARGET ~ Bernoulli(sigmoid(b - 2 * z(mean EXT_SOURCE) - age_weight * z(DAYS_BIRTH))),
    where the intercept b is solved so that the expected target rate is 0.2.
    """
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    ext = np.column_stack(
        [np.clip(0.5 + 0.15 * (0.8 * latent + 0.6 * rng.normal(size=n)), 0.0, 1.0) for _ in range(3)]
    )
    age_years = rng.integers(20, 70, size=n)
    days_birth = age_years * 365 + rng.integers(0, 365, size=n)

    ext_mean = ext.mean(axis=1)
    z_ext = (ext_mean - ext_mean.mean()) / ext_mean.std()
    z_age = (days_birth - days_birth.mean()) / days_birth.std()
    score = -2.0 * z_ext - age_weight * z_age

    lo, hi = -20.0, 20.0  # bisection for the intercept giving the target rate
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(mid + score).mean() < TARGET_RATE:
            lo = mid
        else:
            hi = mid
    target = (rng.random(n) < _sigmoid((lo + hi) / 2 + score)).astype(int)

    ext[rng.random(n) < 0.1, 0] = np.nan  # ~10% missing in EXT_SOURCE_1
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100_000, 100_000 + n),
            "TARGET": target,
            "EXT_SOURCE_1": ext[:, 0],
            "EXT_SOURCE_2": ext[:, 1],
            "EXT_SOURCE_3": ext[:, 2],
            "DAYS_BIRTH": days_birth,
            "CODE_GENDER": rng.integers(0, 2, size=n),
            "AMT_CREDIT": np.round(rng.lognormal(mean=12.8, sigma=0.5, size=n), 2),
        }
    )
    for i in range(10):
        df[f"NOISE_{i}"] = rng.normal(size=n)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Model input: every column except ids, target and the protected attribute."""
    return df.drop(columns=[*NON_FEATURE_COLUMNS, *PROTECTED_COLUMNS])


@pytest.fixture
def synth() -> pd.DataFrame:
    return synthetic_df()


@pytest.fixture
def synthetic_data_dir(tmp_path: Path, *, n: int = 500, age_weight: float = 0.3) -> Path:
    """Write the `processed/` layout of the training pipeline; return the root dir."""
    full = synthetic_df(n=n, age_weight=age_weight)
    train, holdout = train_test_split(
        full, test_size=HOLDOUT_FRACTION, stratify=full["TARGET"], random_state=0
    )
    train = train.reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)
    test = synthetic_df(n=200, seed=1).drop(columns="TARGET")
    test["SK_ID_CURR"] += 1_000_000  # ids must not collide with train/holdout

    for frame in (train, holdout, test):
        for col in ('AMT_ANNUITY', 'AMT_INCOME_TOTAL', 'AMT_GOODS_PRICE'):
            frame[col] = 100.0
        for col in ('DAYS_EMPLOYED', 'OWN_CAR_AGE', 'DAYS_LAST_PHONE_CHANGE'):
            frame[col] = 1.0

    processed = tmp_path / "processed"
    processed.mkdir()
    train.to_parquet(processed / "train_features.parquet", index=False)
    holdout.to_parquet(processed / "holdout_features.parquet", index=False)
    test.to_parquet(processed / "test_features.parquet", index=False)

    import joblib

    from tests.test_feature_runtime import relational_tables
    tables = {'application_train': pd.concat([train, holdout]), 'application_test': test}
    tables = relational_tables.__wrapped__(tables)
    # Repeat tiny histories for every application client so each fold can fit its vocabulary.
    for name in list(tables):
        if name.startswith('application') or name == 'bureau_balance':
            continue
        row = tables[name].iloc[[0]]
        tables[name] = pd.concat([row] * len(full), ignore_index=True)
        tables[name]['SK_ID_CURR'] = full.SK_ID_CURR.to_numpy()
        if name == 'bureau':
            tables[name]['SK_ID_BUREAU'] = full.SK_ID_CURR.to_numpy()
    tables['bureau_balance'] = pd.DataFrame({
        'SK_ID_BUREAU': full.SK_ID_CURR.to_numpy(), 'MONTHS_BALANCE': -1, 'STATUS': '0',
    })
    joblib.dump(tables, processed / 'tables.joblib')
    (processed / "holdout_ids.json").write_text(
        json.dumps([int(i) for i in holdout["SK_ID_CURR"]])
    )
    return tmp_path


def _reset_mlflow_globals() -> None:
    mlflow.set_tracking_uri(None)
    mlflow.tracking.fluent._active_experiment_id = None  # no public reset for set_experiment
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path, monkeypatch):
    """Keep MLflow out of the repo and out of other tests.

    The env var selects a per-test sqlite store; chdir sends the default artifact root
    (./mlruns for sqlite stores) into tmp_path; the process-wide tracking URI and active
    experiment that `set_tracking_uri` / `set_experiment` cache are reset around the test.
    """
    _reset_mlflow_globals()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    yield
    _reset_mlflow_globals()
