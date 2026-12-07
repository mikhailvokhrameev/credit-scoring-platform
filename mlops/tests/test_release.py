import json
from types import SimpleNamespace as NS

import joblib
import numpy as np
import pytest

from src.features.runtime import FeatureBuilder
from src.models import release
from tests.test_feature_runtime import tables as tables


def candidate(tmp_path, name, tables, loss=10, holdout=.7):
    bundle, snapshot = tmp_path / name / 'bundle', tmp_path / name / 'snapshot'
    bundle.mkdir(parents=True)
    snapshot.mkdir()
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))
    joblib.dump(builder, bundle / 'feature_builder.joblib')
    application = tables['application_test'].drop(columns='TARGET').copy()
    history = builder.history_features(tables)
    features = builder.transform_application(application, history).astype(float)
    schema = [{'name': name, 'dtype': str(dtype)} for name, dtype in features.dtypes.items()]
    metadata = {'feature_set_id': 'features', 'preprocessing_id': 'prep',
                'provenance': {'run_id': name}, 'thresholds': {'best_business_threshold': .4},
                'metrics': {'final_oof_business_loss': loss, 'final_oof_roc_auc': .8, 'holdout_roc_auc': holdout}}
    for file, value in [('metadata.json', metadata), ('thresholds.json', metadata['thresholds']),
                        ('schema.json', schema), ('manifest.json', {})]:
        (bundle / file).write_text(json.dumps(value))
    manifest = {'feature_set_id': 'features', 'preprocessing_id': 'prep', 'run_id': name,
                'presets': {}, 'schema': schema, 'source': 'application_test', 'snapshot_version': 1, 'checksums': {}}
    for filename, frame in [('application.parquet', application), ('history.parquet', history),
                            ('features.parquet', features)]:
        frame.to_parquet(snapshot / filename)
        manifest['checksums'][filename] = release.checksum(snapshot / filename)
    (snapshot / 'manifest.json').write_text(json.dumps(manifest))
    return {'registered_name': f'credit_scoring_{name}', 'version': '1', 'run_id': name,
            'bundle': bundle, 'snapshot': snapshot}


@pytest.fixture(autouse=True)
def validation_boundary(monkeypatch):
    # Synthetic transaction tests; real bundle round trips live in test_bundle.py.
    monkeypatch.setattr(release, 'validate_bundle', lambda p: json.loads((p / 'metadata.json').read_text()))


def test_default_uses_oof_not_holdout(tmp_path, tables):
    a = candidate(tmp_path, 'a', tables, loss=2, holdout=.6)
    b = candidate(tmp_path, 'b', tables, loss=3, holdout=.99)
    result = release.assemble_release([b, a], tmp_path / 'releases', 'first')
    assert json.loads(result.read_text())['default']['registered_name'] == 'credit_scoring_a'


def test_rejected_model_not_in_release():
    class Client:
        def get_model_version_by_alias(self, name, alias):
            return NS(version='2' if name.endswith('xgb') and alias == 'challenger' else '1', run_id=name)
    selected = release.approved_versions(Client(), ['logreg', 'xgb'])
    assert len(selected) == 1 and selected[0]['registered_name'] == 'credit_scoring_logreg'


def test_release_rejects_missing_thresholds(tmp_path, tables):
    c = candidate(tmp_path, 'a', tables)
    (c['bundle'] / 'thresholds.json').unlink()
    with pytest.raises((ValueError, OSError)):
        release.assemble_release([c], tmp_path / 'releases', 'bad')


def test_release_rejects_snapshot_mismatch(tmp_path, tables):
    c = candidate(tmp_path, 'a', tables)
    path = c['snapshot'] / 'manifest.json'
    value = json.loads(path.read_text())
    value['run_id'] = 'other'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='Snapshot'):
        release.assemble_release([c], tmp_path / 'releases', 'bad')


def test_release_is_atomic(tmp_path, tables):
    root = tmp_path / 'releases'
    release.assemble_release([candidate(tmp_path, 'a', tables)], root, 'good', activate=True)
    previous = (root / 'active').resolve()
    c = candidate(tmp_path, 'b', tables)
    (c['snapshot'] / 'features.parquet').write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        release.assemble_release([c], root, 'bad', activate=True)
    assert (root / 'active').resolve() == previous
    assert not (root / 'bad').exists()
    assert not list(root.glob('.stage-*'))


def test_activate_existing_release_and_rollback(tmp_path, tables):
    root = tmp_path / 'releases'
    release.assemble_release([candidate(tmp_path, 'a', tables)], root, 'first')
    release.assemble_release([candidate(tmp_path, 'b', tables)], root, 'second')
    release.activate_release(root, 'first')
    release.activate_release(root, 'second')
    assert (root / 'active').resolve().name == 'second'
    release.rollback_release(root)
    assert (root / 'active').resolve().name == 'first'
    (root / 'second' / 'models/0/snapshot/features.parquet').write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        release.activate_release(root, 'second')
    assert (root / 'active').resolve().name == 'first'


def test_no_approved_models_does_not_activate(tmp_path):
    with pytest.raises(ValueError):
        release.assemble_release([], tmp_path / 'releases', 'empty', activate=True)
    assert not (tmp_path / 'releases' / 'active').exists()


def test_release_rejects_missing_presets(tmp_path, tables):
    c = candidate(tmp_path, 'a', tables)
    path = c['snapshot'] / 'manifest.json'
    value = json.loads(path.read_text())
    value.pop('presets', None)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='presets'):
        release.assemble_release([c], tmp_path / 'releases', 'bad')
