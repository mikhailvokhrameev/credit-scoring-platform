import json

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
                'provenance': {'run_id': name, 'tags': {'oof_protocol_id': 'same-protocol'}},
                'thresholds': {'best_business_threshold': .4},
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
    monkeypatch.setattr(release, 'prepare_serving_bundle', lambda *_: None)


def test_default_uses_oof_not_holdout(tmp_path, tables):
    a = candidate(tmp_path, 'a', tables, loss=2, holdout=.6)
    b = candidate(tmp_path, 'b', tables, loss=3, holdout=.99)
    result = release.assemble_release([b, a], tmp_path / 'releases', 'first')
    assert json.loads(result.read_text())['default']['registered_name'] == 'credit_scoring_a'


def test_default_does_not_rank_incompatible_oof_protocols(tmp_path, tables):
    a = candidate(tmp_path, 'a', tables, loss=10)
    b = candidate(tmp_path, 'b', tables, loss=1)
    path = b['bundle'] / 'metadata.json'
    metadata = json.loads(path.read_text())
    metadata['provenance']['tags']['oof_protocol_id'] = 'other-protocol'
    path.write_text(json.dumps(metadata))
    path = release.assemble_release([a, b], tmp_path / 'releases', 'incompatible')
    assert json.loads(path.read_text())['default']['registered_name'] == a['registered_name']


def test_legacy_versions_are_published_without_comparing_unknown_protocols(tmp_path, tables):
    a = candidate(tmp_path, 'a', tables, loss=10)
    b = candidate(tmp_path, 'b', tables, loss=1)
    b['registered_name'], b['version'] = a['registered_name'], '2'
    for candidate_version in (a, b):
        path = candidate_version['bundle'] / 'metadata.json'
        metadata = json.loads(path.read_text())
        metadata['provenance']['tags'].pop('oof_protocol_id')
        path.write_text(json.dumps(metadata))
    result = release.assemble_release([a, b], tmp_path / 'releases', 'legacy', activate=True)
    manifest = json.loads(result.read_text())
    assert [(entry['version'], entry['run_id']) for entry in manifest['models']] == [('1', 'a'), ('2', 'b')]
    assert manifest['default'] == {'registered_name': a['registered_name'], 'version': '1'}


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


def test_failed_pointer_swap_preserves_rollback(tmp_path, tables, monkeypatch):
    root = tmp_path / 'releases'
    for name in ('first', 'second', 'third'):
        release.assemble_release([candidate(tmp_path, name, tables)], root, name)
    release.activate_release(root, 'first')
    release.activate_release(root, 'second')
    replace = release.os.replace

    def fail_active(source, target):
        if target == root / 'active':
            raise OSError('disk error')
        return replace(source, target)

    with monkeypatch.context() as context:
        context.setattr(release.os, 'replace', fail_active)
        with pytest.raises(OSError, match='disk error'):
            release.activate_release(root, 'third')
    release.rollback_release(root)
    assert (root / 'active').resolve().name == 'first'


def test_invalid_manifest_is_not_activated(tmp_path, tables):
    root = tmp_path / 'releases'
    release.assemble_release([candidate(tmp_path, 'a', tables)], root, 'first', activate=True)
    path = release.assemble_release([candidate(tmp_path, 'b', tables)], root, 'second')
    manifest = json.loads(path.read_text())
    manifest['models'][0]['version'] = ''
    manifest['default']['version'] = ''
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        release.activate_release(root, 'second')
    assert (root / 'active').resolve().name == 'first'


def test_activation_rechecks_default_ranking(tmp_path, tables):
    root = tmp_path / 'releases'
    first = candidate(tmp_path, 'a', tables, loss=1)
    second = candidate(tmp_path, 'b', tables, loss=2)
    release.assemble_release([first], root, 'first', activate=True)
    path = release.assemble_release([first, second], root, 'second')
    manifest = json.loads(path.read_text())
    manifest['default'] = {'registered_name': second['registered_name'], 'version': second['version']}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='OOF ranking'):
        release.activate_release(root, 'second')
    assert (root / 'active').resolve().name == 'first'


def test_rollback_recovers_interrupted_activation(tmp_path, tables, monkeypatch):
    root = tmp_path / 'releases'
    for name in ('first', 'second', 'third'):
        release.assemble_release([candidate(tmp_path, name, tables)], root, name)
    release.activate_release(root, 'first')
    release.activate_release(root, 'second')
    replace = release.os.replace

    def interrupt(source, target):
        if target == root / 'active':
            raise SystemExit('interrupted')
        return replace(source, target)

    with monkeypatch.context() as context:
        context.setattr(release.os, 'replace', interrupt)
        with pytest.raises(SystemExit):
            release.activate_release(root, 'third')
    release.rollback_release(root)
    assert (root / 'active').resolve().name == 'first'


def test_committed_activation_survives_journal_cleanup_failure(tmp_path, tables, monkeypatch):
    root = tmp_path / 'releases'
    for name in ('first', 'second'):
        release.assemble_release([candidate(tmp_path, name, tables)], root, name)
    release.activate_release(root, 'first')
    unlink = type(root).unlink

    def fail_journal(path, *args, **kwargs):
        if path == root / '.activation.json':
            raise OSError('cleanup error')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(type(root), 'unlink', fail_journal)
        release.activate_release(root, 'second')
    assert (root / 'active').resolve().name == 'second'
    release.rollback_release(root)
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
