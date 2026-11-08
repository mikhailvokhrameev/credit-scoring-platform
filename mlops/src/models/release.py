"""Assemble immutable, promotion-approved releases; activate with an atomic symlink swap."""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.config import ROOT, load_params
from src.models.bundle import validate_bundle
from src.models.promote import _alias_version


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def approved_versions(client, models):
    """Require the exact current challenger to have passed promotion."""
    approved = []
    for model in models:
        name = f'credit_scoring_{model}'
        champion = _alias_version(client, name, 'champion')
        challenger = _alias_version(client, name, 'challenger')
        if champion is not None and challenger is not None and (
            champion.version, champion.run_id
        ) == (challenger.version, challenger.run_id):
            approved.append({'registered_name': name, 'version': str(champion.version), 'run_id': champion.run_id})
    return approved


def _validate(candidate):
    bundle, snapshot = Path(candidate['bundle']), Path(candidate['snapshot'])
    metadata = validate_bundle(bundle)
    thresholds = json.loads((bundle / 'thresholds.json').read_text())
    threshold = thresholds.get('best_business_threshold')
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Missing or invalid business threshold')
    if metadata['provenance']['run_id'] != candidate['run_id'] or thresholds != metadata['thresholds']:
        raise ValueError('Bundle provenance/threshold mismatch')
    manifest = json.loads((snapshot / 'manifest.json').read_text())
    if manifest.get('source') != 'application_test' or manifest.get('snapshot_version') != 1:
        raise ValueError('Snapshot source/version mismatch')
    for key, expected in [('run_id', candidate['run_id']), ('feature_set_id', metadata['feature_set_id']),
                          ('preprocessing_id', metadata['preprocessing_id']),
                          ('schema', json.loads((bundle / 'schema.json').read_text()))]:
        if manifest.get(key) != expected:
            raise ValueError(f'Snapshot {key} mismatch')
    names = {'application.parquet', 'history.parquet', 'features.parquet'}
    if set(manifest['checksums']) != names:
        raise ValueError('Snapshot checksums incomplete')
    for name in names:
        if checksum(snapshot / name) != manifest['checksums'][name]:
            raise ValueError(f'Snapshot checksum mismatch: {name}')
    metrics = metadata['metrics']
    for name in ('final_oof_business_loss', 'final_oof_roc_auc'):
        if name not in metrics or not math.isfinite(metrics[name]):
            raise ValueError(f'Missing or nonfinite {name}')
    return metadata, manifest


def assemble_release(candidates, output_dir, release_id, activate=False):
    """Validate staged copies, publish a new immutable directory, optionally swap active.

    Selection consumes OOF metrics only. A failed assembly never modifies active.
    Concurrent assemblies cannot overwrite an existing release ID.
    """
    if not candidates:
        raise ValueError('No promotion-approved models; release remains inactive')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', release_id) or release_id == 'active':
        raise ValueError('Invalid release ID')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / release_id
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix='.stage-', dir=output_dir))
    pointer = output_dir / ('.active-' + staging.name)
    try:
        entries, ranked, seen = [], [], set()
        for index, source in enumerate(candidates):
            key = (source['registered_name'], source['version'])
            if key in seen:
                raise ValueError('Duplicate release model version')
            seen.add(key)
            relative = Path('models') / str(index)
            bundle, snapshot = staging / relative / 'bundle', staging / relative / 'snapshot'
            shutil.copytree(source['bundle'], bundle)
            shutil.copytree(source['snapshot'], snapshot)
            candidate = {**source, 'bundle': bundle, 'snapshot': snapshot}
            metadata, snapshot_manifest = _validate(candidate)
            metrics = metadata['metrics']
            ranked.append((metrics['final_oof_business_loss'], -metrics['final_oof_roc_auc'],
                           source['registered_name'], source['version']))
            cohort = ''.join(snapshot_manifest['checksums'][n] for n in ('application.parquet', 'history.parquet'))
            entries.append({k: source[k] for k in ('registered_name', 'version', 'run_id')} | {
                'bundle': str(relative / 'bundle'), 'bundle_checksum': checksum(bundle / 'manifest.json'),
                'snapshot': str(relative / 'snapshot'), 'snapshot_checksum': checksum(snapshot / 'manifest.json'),
                'snapshot_id': hashlib.sha256(cohort.encode()).hexdigest(),
            })
        _, _, name, version = min(ranked)
        manifest = {'release_version': 1, 'release_id': release_id,
                    'default': {'registered_name': name, 'version': version}, 'models': entries}
        (staging / 'release.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
        staging.rename(destination)
        if activate:
            pointer.symlink_to(release_id, target_is_directory=True)
            os.replace(pointer, output_dir / 'active')
        return destination / 'release.json'
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        pointer.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-id', required=True)
    parser.add_argument('--activate', action='store_true')
    parser.add_argument('--params', type=Path)
    args = parser.parse_args()
    params = load_params(args.params)
    config = params['release']
    client = MlflowClient(tracking_uri=params['mlflow']['tracking_uri'])
    versions = approved_versions(client, config['models'])
    if not versions:
        raise ValueError('No promotion-approved current challengers')
    from src.data.loader import DataLoader
    from src.features.export_demo import export_demo_snapshot
    demo = params['demo']
    tables = DataLoader(raw_dir=str(ROOT / demo['raw_dir']), cache_dir=str(ROOT / demo['cache_dir'])).load_all()
    with tempfile.TemporaryDirectory() as temporary:
        candidates = []
        for index, version in enumerate(versions):
            directory = Path(temporary) / str(index)
            directory.mkdir()
            run = client.get_run(version['run_id'])
            if run.info.status != 'FINISHED':
                raise ValueError('Approved run must be FINISHED')
            bundle = Path(client.download_artifacts(version['run_id'], 'bundle', str(directory)))
            snapshot = export_demo_snapshot(bundle, tables, directory / 'snapshot')
            candidates.append({**version, 'bundle': bundle, 'snapshot': snapshot})
        path = assemble_release(candidates, ROOT / config['output_dir'], args.release_id, args.activate)
        print(path)


if __name__ == '__main__':
    main()
