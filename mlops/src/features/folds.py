"""Prepare learned features only after outer validation and inner ES splits."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import stable_hash
from src.features.pipeline import select_features_ridge
from src.features.runtime import FeatureBuilder


@dataclass
class PreparedFold:
    X_fit: pd.DataFrame
    y_fit: pd.Series
    X_validation: pd.DataFrame
    y_validation: pd.Series
    validation_positions: np.ndarray
    builder: FeatureBuilder
    selected_columns: list[str]
    X_es: pd.DataFrame | None = None
    y_es: pd.Series | None = None


def preparation_fingerprint(tables, ids, y, params, base, splits, *, early_stopping=False):
    """Identity of data, exact split positions, mode, config and feature implementation."""
    h = hashlib.sha256()
    h.update(stable_hash(params).encode())
    h.update(str((base, early_stopping)).encode())
    h.update(np.asarray(ids).tobytes())
    h.update(pd.util.hash_pandas_object(y, index=True).values.tobytes())
    for name, frame in sorted(tables.items()):
        if 'SK_ID_CURR' in frame:
            frame = frame.loc[frame.SK_ID_CURR.isin(ids)]
        elif name == 'bureau_balance':
            bureau = tables['bureau']
            allowed = bureau.loc[bureau.SK_ID_CURR.isin(ids), 'SK_ID_BUREAU']
            frame = frame.loc[frame.SK_ID_BUREAU.isin(allowed)]
        h.update(name.encode())
        h.update(repr(list(zip(frame.columns, frame.dtypes.astype(str)))).encode())
        h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    for train, validation in splits:
        h.update(np.asarray(train).tobytes())
        h.update(np.asarray(validation).tobytes())
        if early_stopping:
            fit, es = train_test_split(
                train, stratify=np.asarray(y)[train], random_state=params['seed'],
                test_size=params['train']['early_stopping_fraction'],
            )
            h.update(np.asarray(ids)[fit].tobytes())
            h.update(np.asarray(ids)[es].tobytes())
    root = Path(__file__).resolve().parents[1]
    for path in sorted([*root.joinpath('features').glob('*.py'), *root.joinpath('data').glob('*.py')]):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def prepare_folds(tables, ids, y, params, *, early_stopping, base=False, n_splits=None, splits=None,
                  progress_callback=None):
    """Build reusable folds; no preprocessing or supervised selection sees ES/validation."""
    ids = np.asarray(ids)
    if len(ids) != len(y) or len(set(ids)) != len(ids):
        raise ValueError('Training ids and labels must align and ids must be unique')
    y = pd.Series(np.asarray(y), index=ids)
    if splits is None:
        splits = StratifiedKFold(
            n_splits=n_splits or params['cv']['n_splits'], shuffle=True, random_state=params['seed']
        ).split(ids, y)
    result = []
    validation_seen = []
    for outer_train, validation in splits:
        outer_train, validation = np.asarray(outer_train), np.asarray(validation)
        if set(outer_train) & set(validation) or set(outer_train) | set(validation) != set(range(len(ids))):
            raise ValueError('Each split must partition training rows')
        validation_seen.extend(validation.tolist())
        fit, es = outer_train, None
        if early_stopping:
            fit, es = train_test_split(
                outer_train, stratify=y.iloc[outer_train], random_state=params['seed'],
                test_size=params['train']['early_stopping_fraction'],
            )
        builder = FeatureBuilder(base=base)
        builder.params = params
        builder.fit(tables, ids[fit])
        X_fit = builder.transform(tables, ids[fit])
        selected, _ = select_features_ridge(X_fit, y.iloc[fit], params['features']['top_n'])
        result.append(PreparedFold(
            X_fit[selected], y.iloc[fit], builder.transform(tables, ids[validation])[selected],
            y.iloc[validation], validation, builder, selected,
            builder.transform(tables, ids[es])[selected] if es is not None else None,
            y.iloc[es] if es is not None else None,
        ))
        if progress_callback is not None:
            progress_callback(len(result))
    if sorted(validation_seen) != list(range(len(ids))):
        raise ValueError('Validation splits must cover every training row exactly once')
    return result
