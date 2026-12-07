import json

import joblib
import pytest
from mlflow.tracking import MlflowClient

from src.data.split import write_split_manifest
from src.models.experiment import data_version, main
from src.models.logreg_model import LogRegModel
from src.models.tuner import OptunaHPOTuner
from src.models.verify_registration import main as verify_registration
from tests.conftest import synthetic_df


def prepare_version(data_dir):
    cache = data_dir / 'cache'
    cache.mkdir(exist_ok=True)
    raw = synthetic_df()
    for column in ('AMT_ANNUITY', 'AMT_INCOME_TOTAL', 'AMT_GOODS_PRICE'):
        raw[column] = 100.0
    for column in ('DAYS_EMPLOYED', 'OWN_CAR_AGE', 'DAYS_LAST_PHONE_CHANGE'):
        raw[column] = 1.0
    raw.to_parquet(cache / 'application_train.parquet', index=False)
    processed = data_dir / 'processed'
    tables_path = processed / 'tables.joblib'
    tables = joblib.load(tables_path)
    joblib.dump({name: frame for name, frame in tables.items() if not name.startswith('application')}, tables_path)
    holdout = json.loads((processed / 'holdout_ids.json').read_text())
    write_split_manifest(raw, holdout, seed=0, holdout_size=0.2,
                         source_path=cache / 'application_train.parquet',
                         output_path=processed / 'split_manifest.json')
    return data_version(data_dir)


def test_research_runs_are_independent_and_do_not_need_holdout(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    processed = synthetic_data_dir / 'processed'
    (synthetic_data_dir / 'cache/application_train.parquet').unlink()
    (processed / 'holdout_features.parquet').unlink()
    (processed / 'test_features.parquet').unlink()
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: logreg
mode: research
data_version: {version}
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  cv: {{n_splits: 2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 1.0}}
''')
    args = [str(config), '--data-dir', str(synthetic_data_dir), '--artifact-dir', str(tmp_path / 'artifacts')]
    main(args)
    main(args)
    runs = list((tmp_path / 'artifacts/runs').iterdir())
    assert len(runs) == 2
    for run_dir in runs:
        metrics = json.loads((run_dir / 'logreg_model/metrics.json').read_text())
        assert 'final_oof_roc_auc' in metrics
        assert not any(key.startswith('holdout_') for key in metrics)
        run = MlflowClient().get_run(run_dir.name)
        assert run.info.status == 'FINISHED'
        assert run.data.tags['evaluation_protocol'] == 'cv_oof_no_holdout'


def test_candidate_rejects_search_and_unfixed_threshold(tmp_path):
    config = tmp_path / 'candidate.yaml'
    config.write_text('''name: candidate
model: logreg
mode: candidate
data_version: synthetic
params:
  hpo: {trials: 0}
fixed_params: {C: 1.0}
''')
    with pytest.raises(ValueError, match='fixed threshold'):
        main([str(config)])


def test_rejects_wrong_prepared_split(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: logreg
mode: research
data_version: {version}
split_sha256: incorrect
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 1.0}}
''')
    with pytest.raises(ValueError, match='split_sha256'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


def test_rejects_seed_that_does_not_match_prepared_split(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: logreg
mode: research
data_version: {version}
params:
  seed: 1
  data: {{holdout_size: 0.2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 1.0}}
''')
    with pytest.raises(ValueError, match='configured seed and holdout size'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


def test_rejects_changed_prepared_training_data(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    train_path = synthetic_data_dir / 'processed/train_features.parquet'
    train_path.write_bytes(train_path.read_bytes() + b'changed')
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: logreg
mode: research
data_version: {version}
params:
  hpo: {{trials: 0}}
fixed_params: {{C: 1.0}}
''')
    with pytest.raises(ValueError, match='does not match data_version'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


def test_candidate_rejects_changed_monitoring_data(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    config = tmp_path / 'candidate.yaml'
    config.write_text(f'''name: candidate
model: logreg
mode: candidate
data_version: {version}
monitoring_data_sha256: incorrect
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 0.5}}
threshold: 0.23
''')
    with pytest.raises(ValueError, match='monitoring_data_sha256'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


def test_candidate_records_fixed_threshold(synthetic_data_dir, tmp_path, monkeypatch):
    version = prepare_version(synthetic_data_dir)
    config = tmp_path / 'candidate.yaml'
    config.write_text(f'''name: candidate
model: logreg
mode: candidate
data_version: {version}
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  cv: {{n_splits: 2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 0.5}}
threshold: 0.23
''')
    main([str(config), '--data-dir', str(synthetic_data_dir), '--artifact-dir', str(tmp_path / 'artifacts')])
    run_dir, = (tmp_path / 'artifacts/runs').iterdir()
    model_dir = run_dir / 'logreg_model'
    thresholds = json.loads((model_dir / 'bundle/thresholds.json').read_text())
    metrics = json.loads((model_dir / 'metrics.json').read_text())
    assert thresholds['best_business_threshold'] == 0.23
    assert 'holdout_roc_auc' in metrics
    assert MlflowClient().get_run(run_dir.name).info.status == 'FINISHED'
    verify_registration(['--model', 'logreg', '--bundle', str(model_dir / 'bundle')])
    monkeypatch.setenv('MLFLOW_TRACKING_URI', f'sqlite:///{tmp_path / "other.db"}')
    with pytest.raises(RuntimeError, match='not registered in the target MLflow'):
        verify_registration(['--model', 'logreg', '--bundle', str(model_dir / 'bundle')])


def test_study_resume_requires_matching_fingerprint(tmp_path):
    storage = f'sqlite:///{tmp_path / "optuna.db"}'
    OptunaHPOTuner(LogRegModel, storage, 'baseline', 42, {}, compatibility='first')
    OptunaHPOTuner(LogRegModel, storage, 'baseline', 42, {}, resume=True, compatibility='first')
    with pytest.raises(ValueError, match='incompatible'):
        OptunaHPOTuner(LogRegModel, storage, 'baseline', 42, {}, resume=True, compatibility='different')
