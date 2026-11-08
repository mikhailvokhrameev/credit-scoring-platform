"""Real synthetic Parquet proves disk activation is as strict as serving readiness."""
import json
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.models.release import assemble_release, checksum

from app.main import create_app
from app.registry import Registry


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
