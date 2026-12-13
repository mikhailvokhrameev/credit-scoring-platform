"""Assemble immutable, promotion-approved releases; activate with an atomic symlink swap."""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

import joblib
from filelock import FileLock
from mlflow.tracking import MlflowClient

from src.config import ROOT, load_params
from src.features.snapshot import validate_snapshot
from src.models.bundle import validate_bundle
from src.models.promote import APPROVAL_POLICY, APPROVAL_TAG
from src.models.release_manifest import ReleaseManifest
from src.models.serving_bundle import prepare_serving_bundle


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def approved_versions(client, models):
    """Resolve explicit versions with a recorded gate decision."""
    approved = []
    for name, number in models:
        version = client.get_model_version(name, str(number))
        try:
            decision = json.loads(version.tags[APPROVAL_TAG])
            if (
                decision.get('policy') != APPROVAL_POLICY
                or decision['run_id'] != version.run_id
                or not re.fullmatch(r'[a-f0-9]{64}', decision['bundle_checksum'])
            ):
                raise ValueError('Invalid approval')
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError(f'No valid approval for {name} version {number}') from None
        run = client.get_run(version.run_id)
        if run.info.status != 'FINISHED' or run.info.end_time is None:
            raise ValueError('Approved run must be FINISHED')
        approved.append({'registered_name': name, 'version': str(version.version), 'run_id': version.run_id,
                         'approved_checksum': decision['bundle_checksum'],
                         'trained_at': datetime.fromtimestamp(run.info.end_time / 1000, timezone.utc).isoformat()})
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
    manifest, *_ = validate_snapshot(
        snapshot, metadata, json.loads((bundle / 'schema.json').read_text()),
        joblib.load(bundle / 'feature_builder.joblib'),
    )
    metrics = metadata['metrics']
    for name in ('final_oof_business_loss', 'final_oof_roc_auc'):
        if name not in metrics or not math.isfinite(metrics[name]):
            raise ValueError(f'Missing or nonfinite {name}')
    prepared = prepare_serving_bundle(bundle, metadata)
    if prepared is not None:
        prepared[-1].cleanup()
    return metadata, manifest


def _release_path(root, release_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', release_id) or release_id in ('active', 'previous'):
        raise ValueError('Invalid release ID')
    path = root / release_id
    if path.is_symlink() or not path.is_dir():
        raise ValueError('Release must be an existing directory')
    return path


def _default_version(ranked, protocols):
    # The first explicitly selected version anchors the comparable group. Unknown
    # protocols stand alone, so their OOF scores are never compared to another run.
    first = protocols[0]
    comparable = [ranked[0]] if first is None else [rank for rank, protocol in zip(ranked, protocols)
                                                    if protocol == first]
    _, _, name, version = min(comparable)
    return {'registered_name': name, 'version': version}


def _validate_release(path, release_id):
    manifest = ReleaseManifest.model_validate_json((path / 'release.json').read_text()).model_dump()
    if manifest['release_version'] != 1 or manifest['release_id'] != release_id or not manifest['models']:
        raise ValueError('Invalid release manifest')
    seen, ranked, protocols = set(), [], []
    for entry in manifest['models']:
        key = (entry['registered_name'], entry['version'])
        if key in seen:
            raise ValueError('Duplicate release model version')
        seen.add(key)
        paths = {}
        for kind in ('bundle', 'snapshot'):
            relative = Path(entry[kind])
            resolved = (path / relative).resolve()
            if relative.is_absolute() or '..' in relative.parts or not resolved.is_relative_to(path.resolve()):
                raise ValueError('Artifact path escapes release')
            if checksum(resolved / 'manifest.json') != entry[f'{kind}_checksum']:
                raise ValueError('Artifact checksum mismatch')
            paths[kind] = resolved
        metadata, snapshot = _validate({**entry, **paths})
        metrics = metadata['metrics']
        ranked.append((metrics['final_oof_business_loss'], -metrics['final_oof_roc_auc'], *key))
        protocols.append(metadata['provenance'].get('tags', {}).get('oof_protocol_id'))
        cohort = ''.join(snapshot['checksums'][n] for n in ('application.parquet', 'history.parquet'))
        if entry['snapshot_id'] != hashlib.sha256(cohort.encode()).hexdigest():
            raise ValueError('Snapshot identity mismatch')
    default = manifest['default']
    if (default['registered_name'], default['version']) not in seen:
        raise ValueError('Default model absent from release')
    if default != _default_version(ranked, protocols):
        raise ValueError('Default model does not match OOF ranking')


def _swap_pointer(root, pointer, target):
    temporary = root / ('.' + pointer + '-' + uuid.uuid4().hex)
    try:
        temporary.symlink_to(target, target_is_directory=True)
        os.replace(temporary, root / pointer)
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)


def _recover_activation(root):
    journal = root / '.activation.json'
    if not journal.exists():
        return
    state = json.loads(journal.read_text())
    active = root / 'active'
    current = os.readlink(active) if active.is_symlink() else None
    if current == state['old_active']:
        if state['old_previous'] is None:
            (root / 'previous').unlink(missing_ok=True)
        else:
            _swap_pointer(root, 'previous', state['old_previous'])
    elif current != state['new_active']:
        raise ValueError('Activation journal does not match active release')
    journal.unlink()


def activate_release(output_dir, release_id):
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / '.activation.lock')):
        _recover_activation(root)
        _activate_locked(root, release_id)


def _activate_locked(root, release_id):
    path = _release_path(root, release_id)
    _validate_release(path, release_id)
    active = root / 'active'
    old = os.readlink(active) if active.is_symlink() else None
    previous = root / 'previous'
    old_previous = os.readlink(previous) if previous.is_symlink() else None
    if old == release_id:
        return
    journal = root / '.activation.json'
    temporary = root / ('.activation-' + uuid.uuid4().hex)
    try:
        with temporary.open('x') as file:
            json.dump({'old_active': old, 'old_previous': old_previous, 'new_active': release_id}, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, journal)
        if old is not None:
            _swap_pointer(root, 'previous', old)
        _swap_pointer(root, 'active', release_id)
        # Once active changes, cleanup failure must not report a failed activation.
        with suppress(OSError):
            journal.unlink()
    except Exception:
        _recover_activation(root)
        raise
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)


def rollback_release(output_dir):
    root = Path(output_dir).resolve()
    with FileLock(str(root / '.activation.lock')):
        _recover_activation(root)
        previous = root / 'previous'
        if not previous.is_symlink():
            raise ValueError('No previous release')
        _activate_locked(root, os.readlink(previous))


def assemble_release(candidates, output_dir, release_id, activate=False):
    """Validate staged copies, publish a new immutable directory, optionally swap active.

    Selection consumes OOF metrics only. A failed assembly never modifies active.
    Concurrent assemblies cannot overwrite an existing release ID.
    """
    if not candidates:
        raise ValueError('No promotion-approved models; release remains inactive')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', release_id) or release_id in ('active', 'previous'):
        raise ValueError('Invalid release ID')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / release_id
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix='.stage-', dir=output_dir))
    try:
        entries, ranked, seen, protocols = [], [], set(), []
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
            protocols.append(metadata['provenance'].get('tags', {}).get('oof_protocol_id'))
            metrics = metadata['metrics']
            ranked.append((metrics['final_oof_business_loss'], -metrics['final_oof_roc_auc'],
                           source['registered_name'], source['version']))
            cohort = ''.join(snapshot_manifest['checksums'][n] for n in ('application.parquet', 'history.parquet'))
            entries.append({k: source[k] for k in ('registered_name', 'version', 'run_id')} | {
                'bundle': str(relative / 'bundle'), 'bundle_checksum': checksum(bundle / 'manifest.json'),
                'snapshot': str(relative / 'snapshot'), 'snapshot_checksum': checksum(snapshot / 'manifest.json'),
                'snapshot_id': hashlib.sha256(cohort.encode()).hexdigest(),
            } | ({'trained_at': source['trained_at']} if source.get('trained_at') else {}))
        manifest = {'release_version': 1, 'release_id': release_id,
                    'default': _default_version(ranked, protocols), 'models': entries}
        ReleaseManifest.model_validate(manifest)
        (staging / 'release.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
        staging.rename(destination)
        if activate:
            activate_release(output_dir, release_id)
        return destination / 'release.json'
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-id')
    parser.add_argument('--activate', action='store_true')
    parser.add_argument('--activate-existing', metavar='RELEASE_ID')
    parser.add_argument('--rollback', action='store_true')
    parser.add_argument('--params', type=Path)
    parser.add_argument('--model-version', nargs=2, action='append', metavar=('NAME', 'VERSION'),
                        help='Exact approved registered name and version; repeat for each model')
    args = parser.parse_args()
    params = load_params(args.params)
    config = params['release']
    if args.activate_existing or args.rollback:
        if bool(args.activate_existing) == args.rollback or args.release_id or args.activate or args.model_version:
            parser.error('Choose one activation or rollback operation')
        if args.rollback:
            rollback_release(ROOT / config['output_dir'])
        else:
            activate_release(ROOT / config['output_dir'], args.activate_existing)
        return
    if not args.release_id or not args.model_version:
        parser.error('Assembly requires --release-id and at least one --model-version')
    client = MlflowClient(tracking_uri=params['mlflow']['tracking_uri'])
    versions = approved_versions(client, args.model_version)
    if not versions:
        raise ValueError('No promotion-approved versions selected')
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
            if checksum(bundle / 'manifest.json') != version['approved_checksum']:
                raise ValueError('Bundle differs from approved version')
            snapshot = export_demo_snapshot(bundle, tables, directory / 'snapshot', demo_config=demo)
            candidates.append({**version, 'bundle': bundle, 'snapshot': snapshot})
        path = assemble_release(candidates, ROOT / config['output_dir'], args.release_id, args.activate)
        print(path)


if __name__ == '__main__':
    main()
