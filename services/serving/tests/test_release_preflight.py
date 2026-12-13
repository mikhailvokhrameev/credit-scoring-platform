"""Real synthetic Parquet proves disk activation is as strict as serving readiness."""
import copy
import json
import shutil

import joblib
import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from src.features.export_demo import export_demo_snapshot
from src.models.bundle import export_bundle, record_training_config
from src.models.logreg_model import LogRegModel
from src.models.promote import promote
from src.models.release import (
    activate_release,
    approved_versions,
    assemble_release,
    checksum,
    rollback_release,
)

from app.main import create_app
from app.registry import Registry


def test_two_approved_versions_publish_activate_and_rollback(releases, tmp_path):
    root, _, _, _, builder, tables = releases
    client = MlflowClient()
    name = 'credit_scoring_logreg_integration'
    client.create_registered_model(name)
    params = copy.deepcopy(builder.params)
    gate_params = copy.deepcopy(params)
    gate_params['mlflow']['tracking_uri'] = mlflow.get_tracking_uri()
    gate_params['fairness']['di_min'] = .8
    gate_params['gate']['auc_epsilon'] = .005
    state = tmp_path / 'state'
    shutil.copytree(root / 'state', state)
    X = pd.read_parquet(state / 'shap_background.parquet')
    targets = tables['application_train']['TARGET'].to_numpy()
    versions = []
    for index, c in enumerate((.5, 1.0), start=1):
        wrapper = LogRegModel(params={'C': c, 'random_state': 42}).fit(X, targets)
        joblib.dump(wrapper, state / 'model.joblib')
        with mlflow.start_run() as run:
            record_training_config(params)
            mlflow.log_metrics({'holdout_roc_auc': .8, 'holdout_fairness_min_di': .9,
                                'holdout_fairness_age_di_ratio': .9, 'holdout_fairness_age_eo_gap': .1,
                                'holdout_fairness_gender_di_ratio': .95, 'holdout_fairness_gender_eo_gap': .05,
                                'final_oof_business_loss': float(index), 'final_oof_roc_auc': .8})
            mlflow.log_dict({'best_business_threshold': .4}, 'inference/thresholds.json')
            mlflow.log_artifacts(str(state), 'inference_state')
            bundle = export_bundle(run.info.run_id, tmp_path / f'bundle-{index}', gate_params)
            if index == 1:
                # Older bundles were exported while the run was active without a date.
                metadata_path = bundle / 'metadata.json'
                metadata = json.loads(metadata_path.read_text())
                metadata['provenance']['trained_at'] = None
                metadata_path.write_text(json.dumps(metadata))
                manifest_path = bundle / 'manifest.json'
                bundle_manifest = json.loads(manifest_path.read_text())
                bundle_manifest['metadata.json'] = checksum(metadata_path)
                manifest_path.write_text(json.dumps(bundle_manifest))
                mlflow.log_artifacts(str(bundle), 'bundle')
        version = client.create_model_version(name, source=f'runs:/{run.info.run_id}/model', run_id=run.info.run_id)
        client.set_registered_model_alias(name, 'challenger', version.version)
        assert promote(name, gate_params, client)
        versions.append((name, str(version.version)))
    with mlflow.start_run() as rejected:
        mlflow.log_metrics({'holdout_roc_auc': .5, 'holdout_fairness_min_di': .9})
    rejected_version = client.create_model_version(
        name, source=f'runs:/{rejected.info.run_id}/model', run_id=rejected.info.run_id
    )
    client.set_registered_model_alias(name, 'challenger', rejected_version.version)
    assert not promote(name, gate_params, client)
    approved = approved_versions(client, versions)
    candidates = []
    demo = {**params['demo'], 'holdout_ids': str(root / 'holdout.json')}
    for index, version in enumerate(approved, start=1):
        bundle = tmp_path / f'bundle-{index}'
        snapshot = export_demo_snapshot(bundle, tables, tmp_path / f'snapshot-{index}', demo_config=demo)
        candidates.append({**version, 'bundle': bundle, 'snapshot': snapshot})
    output = tmp_path / 'releases'
    assemble_release(candidates[:1], output, 'first')
    assemble_release(candidates, output, 'second')
    activate_release(output, 'first')
    activate_release(output, 'second')
    registry = Registry()
    registry.reload(output / 'active/release.json')
    with TestClient(create_app(registry)) as http:
        catalog = http.get('/v1/models').json()
    assert [item['model']['version'] for item in catalog['models']] == ['1', '2']
    assert [item['run_id'] for item in catalog['models']] == [item['run_id'] for item in approved]
    assert [item['trained_at'] for item in catalog['models']] == [item['trained_at'] for item in approved]
    rollback_release(output)
    registry.reload(output / 'active/release.json')
    assert registry.active.release_id == 'first'


def test_semantic_mismatch_preserves_disk_pointer_and_fresh_readiness(releases, tmp_path):
    root, _path, manifest, *_ = releases
    entry = next(item for item in manifest['models'] if item['registered_name'] == 'logreg')
    bundle, snapshot = tmp_path / 'bundle', tmp_path / 'snapshot'
    shutil.copytree(root / entry['bundle'], bundle)
    shutil.copytree(root / entry['snapshot'], snapshot)
    metadata_path = bundle / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['metrics'].update(final_oof_business_loss=10., final_oof_roc_auc=.8)
    metadata_path.write_text(json.dumps(metadata))
    bundle_manifest = json.loads((bundle / 'manifest.json').read_text())
    bundle_manifest['metadata.json'] = checksum(metadata_path)
    (bundle / 'manifest.json').write_text(json.dumps(bundle_manifest))
    candidate = {key: entry[key] for key in ('registered_name', 'version', 'run_id')}
    candidate.update(bundle=bundle, snapshot=snapshot)
    output = tmp_path / 'releases'
    assemble_release([candidate], output, 'good', activate=True)
    original = (output / 'active').resolve()
    registry = Registry()
    registry.reload(output / 'active/release.json')
    features = pd.read_parquet(snapshot / 'features.parquet')
    features.iloc[0, 0] += 123.
    features.to_parquet(snapshot / 'features.parquet')
    snapshot_manifest = json.loads((snapshot / 'manifest.json').read_text())
    snapshot_manifest['checksums']['features.parquet'] = checksum(snapshot / 'features.parquet')
    (snapshot / 'manifest.json').write_text(json.dumps(snapshot_manifest))
    with pytest.raises(ValueError, match='Snapshot feature schema/values'):
        assemble_release([candidate], output, 'bad', activate=True)
    assert (output / 'active').resolve() == original
    assert not (output / 'bad').exists()
    assert not list(output.glob('.stage-*'))
    assert registry.active.release_id == 'good'
    with TestClient(create_app(Registry(), manifest_path=output / 'active/release.json')) as client:
        assert client.get('/health/ready').json() == {'status': 'ready', 'release_id': 'good'}


def test_all_snapshot_checksums_precede_parquet_reads(releases, tmp_path, monkeypatch):
    from src.features import snapshot as validation

    root, _path, manifest, _models, builder, _tables = releases
    entry = next(item for item in manifest['models'] if item['registered_name'] == 'logreg')
    snapshot = tmp_path / 'snapshot'
    shutil.copytree(root / entry['snapshot'], snapshot)
    (snapshot / 'features.parquet').write_bytes(b'corrupt')
    bundle = root / entry['bundle']
    metadata = json.loads((bundle / 'metadata.json').read_text())
    schema = json.loads((bundle / 'schema.json').read_text())
    monkeypatch.setattr(validation.pd, 'read_parquet', lambda *_: pytest.fail('Read before all hashes passed'))
    with pytest.raises(ValueError, match='checksum mismatch'):
        validation.validate_snapshot(snapshot, metadata, schema, builder)
