"""Shared integrity and semantic validation of unlabeled serving snapshots."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.features.scenarios import build_scenario_features


def validate_snapshot(directory, metadata, schema, builder):
    """Check every payload checksum before reading Parquet or rebuilding features.

    Both release assembly and serving call this exact contract. Only the fitted
    builder transforms unlabeled application/history rows; nothing is fitted.
    """
    directory = Path(directory).resolve()
    snapshot = json.loads((directory / 'manifest.json').read_text())
    if snapshot.get('snapshot_version') != 1 or snapshot.get('source') != 'application_test':
        raise ValueError('Unsupported demonstration snapshot')
    for name in ('feature_set_id', 'preprocessing_id'):
        if snapshot.get(name) != metadata[name]:
            raise ValueError(f'Snapshot {name} differs from bundle')
    if snapshot.get('run_id') != metadata['provenance']['run_id'] or snapshot.get('schema') != schema:
        raise ValueError('Snapshot run or ordered schema differs from bundle')
    if not isinstance(snapshot.get('presets'), dict):
        raise ValueError('Snapshot presets missing or invalid')
    names = ('application.parquet', 'history.parquet', 'features.parquet')
    if set(snapshot['checksums']) != set(names):
        raise ValueError('Incomplete snapshot checksums')
    paths = {}
    for name in names:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError('Snapshot artifact escapes trusted directory')
        if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot['checksums'][name]:
            raise ValueError(f'Snapshot artifact checksum mismatch: {name}')
        paths[name] = path
    # All three hashes have passed before the first Parquet deserialization.
    application, history, features = (pd.read_parquet(paths[name]) for name in names)
    if any('TARGET' in frame for frame in (application, history, features)):
        raise ValueError('TARGET forbidden in demonstration snapshot')
    if 'SK_ID_CURR' not in application or application.empty or application.SK_ID_CURR.duplicated().any():
        raise ValueError('Invalid snapshot client IDs')
    if not pd.api.types.is_integer_dtype(application.SK_ID_CURR):
        raise ValueError('Snapshot client IDs must be integers')
    if 'SK_ID_CURR' not in history or history.SK_ID_CURR.duplicated().any():
        raise ValueError('Invalid history client IDs')
    if not set(history.SK_ID_CURR).issubset(set(application.SK_ID_CURR)):
        raise ValueError('History outside snapshot cohort')
    expected = build_scenario_features(application, {}, builder, history)
    schema_names = [column['name'] for column in schema]
    schema_types = {column['name']: column['dtype'] for column in schema}
    expected = expected[schema_names].astype(schema_types)
    try:
        pd.testing.assert_frame_equal(expected, features)
    except AssertionError as exc:
        raise ValueError('Snapshot feature schema/values differ from fitted runtime') from exc
    return snapshot, application, history, features
