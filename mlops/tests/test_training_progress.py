import io
import logging

import pytest

from src.models.progress import Progress, training_stage


def test_non_tty_progress_and_failed_stage(caplog):
    stream = io.StringIO()
    with caplog.at_level(logging.INFO):
        with Progress('folds', 2, stream=stream) as progress:
            progress.update()
            progress.update()
        with pytest.raises(ValueError, match='boom'):
            with training_stage('logreg', 'base', 'fit'):
                raise ValueError('boom')
    assert 'folds: 2/2' in caplog.text
    assert 'logreg' in caplog.text and 'base' in caplog.text and 'fit' in caplog.text
    assert 'boom' in caplog.text
    assert '\r' not in stream.getvalue() and '\x1b' not in stream.getvalue()


def test_cv_progress_callback_preserves_predictions(synth):
    import numpy as np

    from src.models.logreg_model import LogRegModel
    from tests.conftest import features

    X, y = features(synth), synth['TARGET']
    args = (X, y, 2, 42, 10, 0.1)
    baseline = LogRegModel().cross_validate(*args)
    events = []
    actual = LogRegModel().cross_validate(*args, progress_callback=lambda *event: events.append(event))
    np.testing.assert_allclose(actual.oof, baseline.oof)
    assert [event[0] for event in events] == [1, 2]
    assert [event[1] for event in events] == actual.fold_auc
    assert all(0 <= event[2] <= 1 for event in events)


def test_tuner_reports_trials_from_each_invocation(tmp_path, synth, monkeypatch, caplog):
    from src.models.base import CVResult
    from src.models.logreg_model import LogRegModel
    from src.models.tuner import OptunaHPOTuner
    from tests.conftest import features

    monkeypatch.setattr(LogRegModel, 'cross_validate', lambda *a, **k: CVResult(None, [], [0.7], []))
    tuner = OptunaHPOTuner(LogRegModel, f'sqlite:///{tmp_path}/optuna.db', 'resume', 42, {})
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            tuner.optimize(features(synth), synth['TARGET'], 1, 30,
                           dict(n_splits=2, seed=42, early_stopping_rounds=10, es_fraction=0.1))
    assert caplog.text.count('HPO trials: 1/1') == 2


def test_tty_progress_closes_on_exception():
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    with pytest.raises(RuntimeError):
        with Progress('CV', 2, stream=stream) as progress:
            progress.update()
            raise RuntimeError('interrupted')
    assert progress.bar.disable
    assert 'CV' in stream.getvalue()


def test_preparation_callback_reports_completed_folds():
    from src.config import load_params
    from src.features.folds import prepare_folds
    from tests.test_fold_preparation import inputs

    tables = inputs()
    app = tables['application']
    params = load_params()
    params['features']['top_n'] = 5
    events = []
    folds = prepare_folds(tables, app.SK_ID_CURR, app.TARGET, params, base=True,
                          early_stopping=False, n_splits=2, progress_callback=events.append)
    assert len(folds) == 2
    assert events == [1, 2]


def test_failed_trials_are_counted(tmp_path, synth, monkeypatch, caplog):
    from src.models.logreg_model import LogRegModel
    from src.models.tuner import OptunaHPOTuner
    from tests.conftest import features

    def fail(*args, **kwargs):
        raise ValueError('training failed')

    monkeypatch.setattr(LogRegModel, 'cross_validate', fail)
    tuner = OptunaHPOTuner(LogRegModel, f'sqlite:///{tmp_path}/failed.db', 'failed', 42, {})
    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError, match='training failed'):
        tuner.optimize(features(synth), synth['TARGET'], 2, 30,
                       dict(n_splits=2, seed=42, early_stopping_rounds=10, es_fraction=0.1))
    assert 'HPO trials: 2/2' in caplog.text


def test_timeout_reports_actual_trials(tmp_path, synth, monkeypatch, caplog):
    import time

    from src.models.base import CVResult
    from src.models.logreg_model import LogRegModel
    from src.models.tuner import OptunaHPOTuner
    from tests.conftest import features

    def slow_cv(*args, **kwargs):
        time.sleep(0.05)
        return CVResult(None, [], [0.7], [])

    monkeypatch.setattr(LogRegModel, 'cross_validate', slow_cv)
    tuner = OptunaHPOTuner(LogRegModel, f'sqlite:///{tmp_path}/timeout.db', 'timeout', 42, {})
    with caplog.at_level(logging.INFO):
        tuner.optimize(features(synth), synth['TARGET'], 10, 0.001,
                       dict(n_splits=2, seed=42, early_stopping_rounds=10, es_fraction=0.1))
    assert 'HPO trials: 1/10' in caplog.text
    assert 'HPO trials: 10/10' not in caplog.text


def test_pruned_trials_are_counted(tmp_path, synth, monkeypatch, caplog):
    import optuna

    from src.models.base import CVResult
    from src.models.logreg_model import LogRegModel
    from src.models.tuner import OptunaHPOTuner
    from tests.conftest import features

    calls = iter([False, True])

    def cv(*args, **kwargs):
        if not next(calls):
            raise optuna.TrialPruned()
        return CVResult(None, [], [0.7], [])

    monkeypatch.setattr(LogRegModel, 'cross_validate', cv)
    tuner = OptunaHPOTuner(LogRegModel, f'sqlite:///{tmp_path}/pruned.db', 'pruned', 42, {})
    with caplog.at_level(logging.INFO):
        tuner.optimize(features(synth), synth['TARGET'], 2, 30,
                       dict(n_splits=2, seed=42, early_stopping_rounds=10, es_fraction=0.1))
    assert 'HPO trials: 2/2' in caplog.text
    assert tuner.study.trials[0].state == optuna.trial.TrialState.PRUNED
