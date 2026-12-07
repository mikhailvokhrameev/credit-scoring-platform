"""Check which split plans the training entry point binds to fingerprints."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_params
from src.features.pipeline import training_side_tables
from src.models import train


@pytest.mark.parametrize(('trials', 'hpo_folds'), [(0, 3), (1, 3), (1, 2)])
def test_fingerprints_cover_prepared_plans_and_preserve_hpo_identity(
    synthetic_data_dir, tmp_path, monkeypatch, trials, hpo_folds
):
    processed = synthetic_data_dir / 'processed'
    tables = joblib.load(processed / 'tables.joblib')
    tables = {name: table for name, table in tables.items() if not name.startswith('application')}
    ids = pd.read_parquet(processed / 'train_features.parquet', columns=['SK_ID_CURR']).SK_ID_CURR
    joblib.dump(training_side_tables(tables, ids), processed / 'tables_train.joblib')
    params = load_params()
    params['cv']['n_splits'] = 2
    params['hpo']['n_splits'] = hpo_folds
    prepared, fingerprinted, compatibility = [], [], []

    def prepare(*args, **kwargs):
        prepared.append(kwargs['splits'])
        return []

    def fingerprint(tables, ids, y, config, base, splits, **kwargs):
        fingerprinted.append(splits)
        return f'fingerprint-{len(fingerprinted)}'

    def stop_after_preparation(config):
        compatibility.append(config)
        raise RuntimeError('preparation observed')

    monkeypatch.setattr(train, 'prepare_folds', prepare)
    monkeypatch.setattr(train, 'preparation_fingerprint', fingerprint)
    monkeypatch.setattr(train.mlflow, 'set_experiment', lambda *_: None)
    monkeypatch.setattr(train, 'stable_hash', stop_after_preparation)
    with pytest.raises(RuntimeError, match='preparation observed'):
        train.run_training('logreg', params, data_dir=synthetic_data_dir, artifact_dir=tmp_path / 'art',
                           trials=trials, research=True, isolated=True)

    def same_splits(actual, expected):
        assert len(actual) == len(expected)
        assert all(np.array_equal(a, c) and np.array_equal(b, d)
                   for (a, b), (c, d) in zip(actual, expected))

    separate_hpo = trials and hpo_folds != 2
    assert len(prepared) == (2 if separate_hpo else 1)
    same_splits(fingerprinted[0], prepared[0] + (prepared[1] if separate_hpo else []))
    if separate_hpo:
        same_splits(fingerprinted[1], prepared[1])
        assert compatibility[0]['data_and_splits'] == 'fingerprint-2'
    else:
        assert len(fingerprinted) == 1
        assert compatibility[0]['data_and_splits'] == 'fingerprint-1'
