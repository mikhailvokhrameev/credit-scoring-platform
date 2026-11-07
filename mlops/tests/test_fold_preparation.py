from copy import deepcopy

import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.config import load_params


def inputs():
    from tests.conftest import synthetic_df
    app = synthetic_df(120)
    for c in ('AMT_ANNUITY', 'AMT_INCOME_TOTAL', 'AMT_GOODS_PRICE'):
        app[c] = 100.0
    for c in ('DAYS_EMPLOYED', 'OWN_CAR_AGE', 'DAYS_LAST_PHONE_CHANGE'):
        app[c] = 1.0
    app['CONTRACT'] = 'common'
    return {'application': app}


def test_fold_transforms_ignore_validation_labels_and_categories():
    from src.features.folds import prepare_folds
    tables = inputs()
    app = tables['application']
    ids, y = app.SK_ID_CURR.to_numpy(), app.TARGET
    splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(ids, y))
    tables['application'].loc[splits[0][1], 'CONTRACT'] = 'validation_only'
    params = load_params()
    params['features']['top_n'] = 5
    before = prepare_folds(tables, ids, y, params, base=True, early_stopping=True, splits=splits)
    changed = deepcopy(tables)
    changed['application'].loc[splits[0][1], 'TARGET'] = 1 - y.iloc[splits[0][1]]
    after = prepare_folds(changed, ids, changed['application'].TARGET, params,
                          base=True, early_stopping=True, splits=splits)
    pd.testing.assert_frame_equal(before[0].X_fit, after[0].X_fit)
    assert before[0].selected_columns == after[0].selected_columns
    assert 'validation_only' not in before[0].builder.app_preprocessor.category_mappings['CONTRACT']
    fit, es, val = map(set, (before[0].X_fit.index, before[0].X_es.index, before[0].X_validation.index))
    assert not (fit & es or fit & val or es & val)
    assert fit | es | val == set(ids)
    assert 'CODE_GENDER' not in before[0].selected_columns


def test_holdout_never_enters_builder_or_selection(monkeypatch):
    from src.features.folds import prepare_folds
    from src.features.runtime import FeatureBuilder
    tables = inputs()
    app = tables['application']
    ids, y = app.SK_ID_CURR.iloc[:100].to_numpy(), app.TARGET.iloc[:100]
    calls = []
    original = FeatureBuilder.fit
    def recording(self, tables, fit_ids):
        calls.append(set(fit_ids))
        return original(self, tables, fit_ids)
    monkeypatch.setattr(FeatureBuilder, 'fit', recording)
    folds = prepare_folds(tables, ids, y, load_params(), base=True, early_stopping=False)
    assert calls and all(c <= set(ids) for c in calls)
    assert all(f.X_es is None for f in folds)
    assert all(set(f.X_fit.index) <= set(ids) for f in folds)


def test_fingerprint_covers_ids_config_mode_and_feature_code():
    from src.features.folds import preparation_fingerprint
    tables = inputs()
    ids = tables['application'].SK_ID_CURR.to_numpy()
    y = tables['application'].TARGET
    p = load_params()
    splits = list(StratifiedKFold(3).split(ids, y))
    a = preparation_fingerprint(tables, ids, y, p, True, splits)
    assert a != preparation_fingerprint(tables, ids[::-1], y, p, True, splits)
    assert a != preparation_fingerprint(tables, ids, y, p, False, splits)
    changed = deepcopy(p)
    changed['features']['top_n'] += 1
    assert a != preparation_fingerprint(tables, ids, y, changed, True, splits)


def test_feature_stage_writes_unfitted_inputs(tmp_path, monkeypatch):
    from src.features import pipeline
    from src.features.runtime import FeatureBuilder
    tables = inputs()
    app = tables.pop('application')
    tables['application_train'] = app.iloc[:100]
    tables['application_test'] = app.iloc[100:].drop(columns='TARGET')
    pipe = pipeline.FeatureEngineeringPipeline.__new__(pipeline.FeatureEngineeringPipeline)
    pipe.output_dir = tmp_path
    pipe.params = load_params()
    pipe.use_cache = True
    from types import SimpleNamespace
    pipe.loader = SimpleNamespace(load_all=lambda **kwargs: tables)
    monkeypatch.setattr(pipeline, 'load_holdout_ids', lambda: app.SK_ID_CURR.iloc[90:100].to_numpy())
    def forbidden(*args, **kwargs):
        raise AssertionError('feature stage fitted preprocessing before CV')
    monkeypatch.setattr(FeatureBuilder, 'fit', forbidden)
    pipe.run()
    assert (tmp_path / 'tables.joblib').exists()
    import joblib
    assert not any(k.startswith('application') for k in joblib.load(tmp_path / 'tables.joblib'))
    assert not (tmp_path / 'selected_features.json').exists()
    for name in ('train', 'holdout', 'test'):
        frame = pd.read_parquet(tmp_path / f'{name}_features.parquet')
        assert {'CODE_GENDER', 'DAYS_BIRTH'} <= set(frame.columns)
    assert 'TARGET' not in pd.read_parquet(tmp_path / 'test_features.parquet')


def test_selection_excludes_columns_empty_in_fit():
    from src.features.pipeline import select_features_ridge
    selected, importance = select_features_ridge(
        pd.DataFrame({'known': [1., 2., 3., 4.], 'empty': [float('nan')] * 4}),
        pd.Series([0, 1, 0, 1]), 300,
    )
    assert selected == ['known']
    assert list(importance.feature) == ['known']


def test_prepared_folds_used_by_cv_and_reused_by_hpo(tmp_path, monkeypatch):
    from src.features.folds import prepare_folds
    from src.features.runtime import FeatureBuilder
    from src.models.logreg_model import LogRegModel
    from src.models.tuner import OptunaHPOTuner
    tables = inputs()
    app = tables['application']
    p = load_params()
    p['features']['top_n'] = 5
    folds = prepare_folds(tables, app.SK_ID_CURR.to_numpy(), app.TARGET, p,
                          base=True, early_stopping=False, n_splits=3)
    def forbidden(*args, **kwargs):
        raise AssertionError('prepared transformations must be reused')
    monkeypatch.setattr(FeatureBuilder, 'fit', forbidden)
    X = pd.DataFrame(index=app.index)
    kwargs = dict(n_splits=3, seed=p['seed'], early_stopping_rounds=10, es_fraction=0.1)
    cv = LogRegModel().cross_validate(X, app.TARGET, **kwargs, prepared_folds=folds)
    assert len(cv.oof) == len(app)
    assert all(m.features_ == f.selected_columns for m, f in zip(cv.models, folds))
    tuner = OptunaHPOTuner(LogRegModel, f'sqlite:///{tmp_path}/study.db', 'prepared', p['seed'], {})
    best = tuner.optimize(X, app.TARGET, n_trials=2, timeout=60, cv_kwargs=kwargs, prepared_folds=folds)
    assert 'C' in best


def test_raw_stage_rejects_missing_protected_columns(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    from src.features import pipeline
    app = inputs()['application'].drop(columns='CODE_GENDER')
    tables = {'application_train': app.iloc[:100], 'application_test': app.iloc[100:]}
    pipe = pipeline.FeatureEngineeringPipeline.__new__(pipeline.FeatureEngineeringPipeline)
    pipe.output_dir, pipe.params, pipe.use_cache = tmp_path, load_params(), True
    pipe.loader = SimpleNamespace(load_all=lambda **kwargs: tables)
    monkeypatch.setattr(pipeline, 'load_holdout_ids', lambda: app.SK_ID_CURR.iloc[90:100].to_numpy())
    with pytest.raises(ValueError, match='CODE_GENDER'):
        pipe.run()


@pytest.mark.parametrize('category_partition', ['validation', 'early_stopping'])
def test_full_folds_ignore_bureau_category_outside_fit(synthetic_data_dir, category_partition):
    import joblib
    from sklearn.model_selection import train_test_split

    from src.features.folds import prepare_folds

    processed = synthetic_data_dir / 'processed'
    tables = joblib.load(processed / 'tables.joblib')
    app = pd.read_parquet(processed / 'train_features.parquet')
    holdout = pd.read_parquet(processed / 'holdout_features.parquet')
    ids, y = app.SK_ID_CURR.to_numpy(), app.TARGET
    params = load_params()
    splits = list(StratifiedKFold(2, shuffle=True, random_state=params['seed']).split(ids, y))
    fit, es = train_test_split(
        splits[0][0], stratify=y.iloc[splits[0][0]], random_state=params['seed'],
        test_size=params['train']['early_stopping_fraction'],
    )
    outside = splits[0][1] if category_partition == 'validation' else es
    tables['bureau']['CREDIT_ACTIVE'] = 'Closed'
    active_ids = set(ids[outside]) | set(holdout.SK_ID_CURR)
    tables['bureau'].loc[tables['bureau'].SK_ID_CURR.isin(active_ids), 'CREDIT_ACTIVE'] = 'Active'
    folds = prepare_folds(tables, ids, y, params, early_stopping=True, splits=splits)
    first = folds[0]
    assert set(first.X_fit.index) == set(ids[fit])
    assert not set(first.X_fit.index) & active_ids
    encoder = first.builder.side['bureau']
    assert 'CREDIT_ACTIVE_Active' not in encoder.encoded_columns
    transformed = first.builder.transform(tables, ids[outside])
    assert transformed['BURO_LAST_ACTIVE_DAYS_CREDIT_MAX'].isna().all()
    assert 'BURO_LAST_ACTIVE_DAYS_CREDIT_MAX' not in first.selected_columns
    assert list(transformed.columns) == first.builder.output_columns
