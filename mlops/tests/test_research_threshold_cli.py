"""Exercise business threshold selection through the public research CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from tests.test_experiment import prepare_version


def test_fair_threshold_cli_uses_only_training_predictions(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    processed = synthetic_data_dir / 'processed'
    for name in ('holdout_features.parquet', 'test_features.parquet', 'tables.joblib'):
        (processed / name).unlink()
    config = tmp_path / 'fair.yaml'
    config.write_text(f'''name: fair-test
model: logreg
mode: research
data_version: {version}
threshold_strategy: fairness_constrained
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  cv: {{n_splits: 2}}
  hpo: {{trials: 0}}
  mlflow: {{tracking_uri: 'sqlite:///{tmp_path / "tracking.db"}'}}
fixed_params: {{C: 1.0, penalty: l2}}
''')
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, '-m', 'src.models.experiment', str(config), '--data-dir', str(synthetic_data_dir),
         '--artifact-dir', str(tmp_path / 'artifacts')],
        cwd=root, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
        check=True, capture_output=True, text=True,
    )
    run = next((tmp_path / 'artifacts/runs').iterdir()) / 'logreg_model'
    predictions = pd.read_parquet(run / 'oof_predictions.parquet')
    train = pd.read_parquet(processed / 'train_features.parquet')
    scores = predictions.probability.to_numpy()
    labels = train.TARGET.to_numpy()
    age = pd.cut(train.DAYS_BIRTH.abs() / 365, [0, 30, 40, 50, 60, 200], right=False)
    groups = [age, train.CODE_GENDER.astype(str)]
    feasible = []
    for threshold in np.unique(np.r_[0., scores, 1.]):
        approved = scores < threshold
        ratios = []
        for group in groups:
            rates = pd.DataFrame({'group': group, 'approved': approved}).groupby(
                'group', observed=True)['approved'].agg(['size', 'mean'])
            rates = rates.loc[rates['size'] >= 30, 'mean']
            ratios.append(rates.min() / rates.max() if len(rates) >= 2 and rates.max() > 0 else np.nan)
        if all(ratio >= .85 for ratio in ratios):
            feasible.append((10 * np.sum((labels == 1) & approved) + np.sum((labels == 0) & ~approved), threshold))
    result = json.loads((run / 'thresholds.json').read_text())
    assert feasible
    assert (result['min_business_loss'], result['best_business_threshold']) == min(feasible)
    metrics = json.loads((run / 'metrics.json').read_text())
    client = MlflowClient(tracking_uri=f'sqlite:///{tmp_path / "tracking.db"}')
    tracked = client.get_run(run.parent.name)
    assert result['run_id'] == tracked.info.run_id
    assert result['data_version'] == tracked.data.tags['data_version'] == version
    assert tracked.data.tags['threshold_strategy'] == 'fairness_constrained'
    for metric in ('final_oof_roc_auc', 'final_oof_business_loss', 'final_oof_fairness_min_di',
                   'final_oof_fairness_gender_di_ratio', 'final_oof_fairness_gender_eo_gap',
                   'final_oof_fairness_age_di_ratio', 'final_oof_fairness_age_eo_gap'):
        assert tracked.data.metrics[metric] == metrics[metric]
    assert metrics['final_oof_fairness_min_di'] >= .85
    logged = json.loads(Path(client.download_artifacts(tracked.info.run_id, 'inference/thresholds.json')).read_text())
    assert logged == result
    assert {item.path for item in client.list_artifacts(tracked.info.run_id, 'oof_guardrails')} >= {
        'oof_guardrails/fairness_age.csv', 'oof_guardrails/fairness_gender.csv'}


def test_fair_threshold_cli_records_infeasible_constraints(synthetic_data_dir, tmp_path):
    version = prepare_version(synthetic_data_dir)
    processed = synthetic_data_dir / 'processed'
    for name in ('holdout_features.parquet', 'test_features.parquet', 'tables.joblib'):
        (processed / name).unlink()
    config = tmp_path / 'infeasible.yaml'
    config.write_text(f'''name: infeasible-test
model: logreg
mode: research
data_version: {version}
threshold_strategy: fairness_constrained
params:
  seed: 0
  data: {{holdout_size: 0.2}}
  cv: {{n_splits: 2}}
  hpo: {{trials: 0}}
  fairness: {{min_group_size: 10000}}
  mlflow: {{tracking_uri: 'sqlite:///{tmp_path / "tracking.db"}'}}
fixed_params: {{C: 1.0, penalty: l2}}
''')
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, '-m', 'src.models.experiment', str(config), '--data-dir', str(synthetic_data_dir),
         '--artifact-dir', str(tmp_path / 'artifacts')],
        cwd=root, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
        capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert 'No feasible threshold' in completed.stderr
    run = next((tmp_path / 'artifacts/runs').iterdir()) / 'logreg_model'
    result = json.loads((run / 'thresholds.json').read_text())
    assert result['status'] == 'no_feasible_threshold'
    assert 'best_business_threshold' not in result
    client = MlflowClient(tracking_uri=f'sqlite:///{tmp_path / "tracking.db"}')
    tracked = client.get_run(run.parent.name)
    assert tracked.info.status == 'FAILED'
    assert tracked.data.tags['data_version'] == version
    logged = json.loads(Path(client.download_artifacts(tracked.info.run_id, 'inference/thresholds.json')).read_text())
    assert logged == result


