import json

import pytest
from mlflow.tracking import MlflowClient

from src.models.experiment import main
from src.models.logreg_model import LogRegModel
from src.models.tuner import OptunaHPOTuner
from src.models.verify_registration import main as verify_registration


def test_research_runs_are_independent_and_do_not_need_holdout(synthetic_data_dir, tmp_path):
    processed = synthetic_data_dir / 'processed'
    (processed / 'holdout_features.parquet').unlink()
    (processed / 'test_features.parquet').unlink()
    config = tmp_path / 'experiment.yaml'
    config.write_text('''name: baseline
model: logreg
mode: research
data_version: synthetic
params:
  cv: {n_splits: 2}
  hpo: {trials: 0}
fixed_params: {C: 1.0}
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
    config = tmp_path / 'experiment.yaml'
    config.write_text('''name: baseline
model: logreg
mode: research
data_version: synthetic
split_sha256: incorrect
params:
  hpo: {trials: 0}
fixed_params: {C: 1.0}
''')
    with pytest.raises(ValueError, match='split_sha256'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


def test_candidate_records_fixed_threshold(synthetic_data_dir, tmp_path, monkeypatch):
    config = tmp_path / 'candidate.yaml'
    config.write_text('''name: candidate
model: logreg
mode: candidate
data_version: synthetic
params:
  cv: {n_splits: 2}
  hpo: {trials: 0}
fixed_params: {C: 0.5}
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
