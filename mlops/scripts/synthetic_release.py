"""Train and publish a synthetic fixture release against the configured MLflow server."""
import argparse
import tempfile
from pathlib import Path

import joblib
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import load_params
from src.features.export_demo import export_demo_snapshot
from src.models.promote import promote
from src.models.release import assemble_release
from src.models.train import run_training
from tests.conftest import synthetic_data_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--two-versions', action='store_true', help='Publish two distinct versions for what-if acceptance')
    args = parser.parse_args()
    params = load_params()
    params['cv']['n_splits'] = 3
    # The small fixture has sampling noise; keep a real, explicit fairness gate.
    params['fairness']['di_min'] = 0.75
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / 'data').mkdir()
        # Keep the age groups large enough for the gate and independent of the target signal.
        data = synthetic_data_dir.__wrapped__(work / 'data', n=5000, age_weight=0.0)
        tables_path = data / 'processed/tables.joblib'
        tables = joblib.load(tables_path)
        demo_ids = tables['application_test']['SK_ID_CURR'].to_numpy()
        for table_name, frame in tables.items():
            if table_name.startswith('application'):
                continue
            extra = pd.concat([frame.iloc[[0]]] * len(demo_ids), ignore_index=True)
            if table_name == 'bureau_balance':
                extra['SK_ID_BUREAU'] = demo_ids
            else:
                extra['SK_ID_CURR'] = demo_ids
                if table_name == 'bureau':
                    extra['SK_ID_BUREAU'] = demo_ids
            tables[table_name] = pd.concat([frame, extra], ignore_index=True)
        joblib.dump(tables, tables_path)
        client = MlflowClient(params['mlflow']['tracking_uri'])
        name = 'credit_scoring_lgbm'
        candidates = []
        for index in range(2 if args.two_versions else 1):
            fixed = {'n_estimators': 80, 'num_leaves': 7 + index, 'n_jobs': 1, 'verbosity': -1}
            run_training('lgbm', params, data_dir=data, artifact_dir=work / f'artifacts-{index}',
                         trials=0, fixed_params=fixed)
            if not promote(name, params, client):
                raise RuntimeError('Synthetic model failed the promotion gate')
            version = client.get_model_version_by_alias(name, 'champion')
            if client.get_run(version.run_id).info.status != 'FINISHED':
                raise RuntimeError('Synthetic model run did not finish')
            (work / f'download-{index}').mkdir()
            bundle = Path(client.download_artifacts(version.run_id, 'bundle', str(work / f'download-{index}')))
            tables = joblib.load(data / 'processed/tables.joblib')
            config = {**params['demo'], 'holdout_ids': str(data / 'processed/holdout_ids.json')}
            snapshot = export_demo_snapshot(bundle, tables, work / f'snapshot-{index}', demo_config=config)
            candidates.append({'registered_name': name, 'version': str(version.version), 'run_id': version.run_id,
                               'bundle': bundle, 'snapshot': snapshot})
        print(assemble_release(candidates, args.output_dir, 'synthetic', activate=True))


if __name__ == '__main__':
    main()
