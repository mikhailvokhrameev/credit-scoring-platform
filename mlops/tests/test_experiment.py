import json

import joblib
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.data.split import training_targets_sha256, write_split_manifest
from src.evaluation.compare_runs import compare_runs
from src.features.pipeline import training_side_tables
from src.models.experiment import data_version, main
from src.models.logreg_model import LogRegModel
from src.models.tuner import OptunaHPOTuner
from src.models.verify_registration import main as verify_registration
from tests.conftest import synthetic_df


def prepare_version(data_dir, research=True):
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
    tables = {name: frame for name, frame in tables.items() if not name.startswith('application')}
    joblib.dump(tables, tables_path)
    train_ids = pd.read_parquet(processed / 'train_features.parquet', columns=['SK_ID_CURR']).SK_ID_CURR
    joblib.dump(training_side_tables(tables, train_ids), processed / 'tables_train.joblib')
    holdout = json.loads((processed / 'holdout_ids.json').read_text())
    write_split_manifest(raw, holdout, seed=0, holdout_size=0.2,
                         source_path=cache / 'application_train.parquet',
                         output_path=processed / 'split_manifest.json')
    return data_version(data_dir, research=research)


@pytest.mark.parametrize(("model", "first_params", "second_params"), [
    ("logreg", "{C: 1.0}", "{C: 0.5}"),
    ("lgbm", "{n_estimators: 5, num_leaves: 3, n_jobs: 1}",
     "{n_estimators: 6, num_leaves: 3, n_jobs: 1}"),
])
def test_research_runs_are_independent_and_do_not_need_holdout(
    synthetic_data_dir, tmp_path, model, first_params, second_params,
):
    version = prepare_version(synthetic_data_dir)
    processed = synthetic_data_dir / 'processed'
    holdout_ids = set(json.loads((processed / 'holdout_ids.json').read_text()))
    train_tables = joblib.load(processed / 'tables_train.joblib')
    assert all(not (set(table.SK_ID_CURR) & holdout_ids)
               for table in train_tables.values() if 'SK_ID_CURR' in table)
    assert set(train_tables['bureau_balance'].SK_ID_BUREAU) <= set(train_tables['bureau'].SK_ID_BUREAU)
    (synthetic_data_dir / 'cache/application_train.parquet').unlink()
    (processed / 'holdout_features.parquet').unlink()
    (processed / 'test_features.parquet').unlink()
    (processed / 'tables.joblib').unlink()
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: {model}
mode: research
data_version: {version}
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  cv: {{n_splits: 2}}
  hpo: {{trials: 0}}
fixed_params: {first_params}
''')
    args = [str(config), '--data-dir', str(synthetic_data_dir), '--artifact-dir', str(tmp_path / 'artifacts')]
    main(args)
    config.write_text(config.read_text().replace(first_params, second_params))
    main(args)
    runs = list((tmp_path / 'artifacts/runs').iterdir())
    assert len(runs) == 2
    protocol_ids = []
    for run_dir in runs:
        metrics = json.loads((run_dir / f'{model}_model/metrics.json').read_text())
        assert 'final_oof_roc_auc' in metrics
        assert all(f'final_oof_fairness_{attr}_{measure}' in metrics
                   for attr in ('age', 'gender') for measure in ('di_ratio', 'eo_gap'))
        assert 'final_oof_fairness_min_di' in metrics
        assert all((run_dir / f'{model}_model/oof_guardrails' / f'fairness_{attr}.csv').exists()
                   for attr in ('age', 'gender'))
        assert not any(key.startswith('holdout_') for key in metrics)
        run = MlflowClient().get_run(run_dir.name)
        assert run.info.status == 'FINISHED'
        assert run.data.tags['evaluation_protocol'] == 'cv_oof_no_holdout'
        protocol_ids.append(run.data.tags['oof_protocol_id'])
    assert protocol_ids[0] == protocol_ids[1]
    comparison = compare_runs(MlflowClient(), [run_dir.name for run_dir in runs])
    assert len(comparison["oof_business_loss_rankings"]) == 1
    assert {run["model"] for run in comparison["runs"]} == {model}
    assert {run["oof_ranking_status"] for run in comparison["runs"]} == {"ranked"}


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


def test_rejects_training_labels_changed_before_versioning(synthetic_data_dir, tmp_path):
    prepare_version(synthetic_data_dir)
    path = synthetic_data_dir / 'processed/train_features.parquet'
    train = pd.read_parquet(path)
    train.loc[0, 'TARGET'] = 1 - train.loc[0, 'TARGET']
    train.to_parquet(path, index=False)
    version = data_version(synthetic_data_dir)
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: logreg
mode: research
data_version: {version}
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 1.0}}
''')
    with pytest.raises(ValueError, match='training rows do not match'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


@pytest.mark.parametrize('table_name', ['bureau', 'bureau_balance'])
def test_research_rejects_side_records_outside_training_split(synthetic_data_dir, tmp_path, table_name):
    prepare_version(synthetic_data_dir)
    processed = synthetic_data_dir / 'processed'
    tables_path = processed / 'tables_train.joblib'
    tables = joblib.load(tables_path)
    source = joblib.load(processed / 'tables.joblib')
    holdout_ids = set(json.loads((processed / 'holdout_ids.json').read_text()))
    id_column = 'SK_ID_CURR' if table_name == 'bureau' else 'SK_ID_BUREAU'
    outside = source[table_name].loc[source[table_name][id_column].isin(holdout_ids)].head(1)
    assert len(outside) == 1
    tables[table_name] = pd.concat([tables[table_name], outside])
    joblib.dump(tables, tables_path)
    version = data_version(synthetic_data_dir)
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'''name: baseline
model: logreg
mode: research
data_version: {version}
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  hpo: {{trials: 0}}
fixed_params: {{C: 1.0}}
''')
    with pytest.raises(ValueError, match='outside the training split'):
        main([str(config), '--data-dir', str(synthetic_data_dir)])


def test_fractional_training_targets_are_rejected():
    with pytest.raises(ValueError, match='binary'):
        training_targets_sha256(pd.DataFrame({'SK_ID_CURR': [1], 'TARGET': [0.5]}))


def test_candidate_rejects_changed_monitoring_data(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir, research=False)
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
    version = prepare_version(synthetic_data_dir, research=False)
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
