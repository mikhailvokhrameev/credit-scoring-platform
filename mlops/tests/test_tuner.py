import copy
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import mlflow
import pytest

from src.config import ROOT, load_params
from src.models.base import CVResult
from src.models.lgbm_model import LGBMModel
from src.models.logreg_model import LogRegModel
from src.models.tuner import OptunaHPOTuner, make_study_name
from tests.conftest import features

CV_KWARGS = dict(n_splits=2, seed=42, early_stopping_rounds=10, es_fraction=0.1)


def test_study_name_changes_with_data_and_config(synth):
    X, y = features(synth), synth["TARGET"]
    p = load_params()
    n1 = make_study_name("lgbm", X, y, p)
    assert make_study_name("lgbm", X.iloc[:-1], y.iloc[:-1], p) != n1
    p2 = copy.deepcopy(p)
    p2["features"]["top_n"] = 200
    assert make_study_name("lgbm", X, y, p2) != n1
    assert make_study_name("lgbm", X, y, p) == n1


def test_all_trials_failed_raises_with_cause(tmp_path, synth, monkeypatch):
    X, y = features(synth), synth["TARGET"]
    monkeypatch.setattr(
        LogRegModel,
        "cross_validate",
        lambda *a, **k: (_ for _ in ()).throw(MemoryError("boom-oom")),
    )
    t = OptunaHPOTuner(LogRegModel, f"sqlite:///{tmp_path}/o.db", "s", 42, {})
    with pytest.raises(RuntimeError, match="boom-oom"):
        t.optimize(X, y, n_trials=2, timeout=60, cv_kwargs=CV_KWARGS)


def test_optimize_returns_best_with_base_params(tmp_path, synth):
    X, y = features(synth), synth["TARGET"]
    t = OptunaHPOTuner(LogRegModel, f"sqlite:///{tmp_path}/o.db", "s", 42, {"device": "cpu"})
    result = t.optimize(X, y, n_trials=2, timeout=120, cv_kwargs=CV_KWARGS)
    assert "C" in result
    assert result["device"] == "cpu"
    assert mlflow.active_run() is None


def test_base_params_reach_search_space(tmp_path, synth, monkeypatch):
    X, y = features(synth), synth["TARGET"]
    seen = []

    def fake_cv(self, X, y, **kwargs):
        seen.append(dict(self.params))
        return CVResult(oof=None, models=[], fold_auc=[0.5], best_iterations=[])

    monkeypatch.setattr(LGBMModel, "cross_validate", fake_cv)
    t = OptunaHPOTuner(LGBMModel, f"sqlite:///{tmp_path}/o.db", "s", 42, {"device": "gpu"})
    result = t.optimize(X, y, n_trials=1, timeout=60, cv_kwargs=CV_KWARGS)
    assert seen[0]["device_type"] == "gpu"
    assert result["device_type"] == "gpu"
    assert result["device"] == "gpu"


def test_resume_preserves_trial_sequence(tmp_path, synth):
    X, y = features(synth), synth["TARGET"]
    storage = f"sqlite:///{tmp_path}/studies.db"
    uninterrupted = OptunaHPOTuner(LogRegModel, storage, "whole", 42, {}, compatibility="same")
    uninterrupted.optimize(X, y, n_trials=4, timeout=120, cv_kwargs=CV_KWARGS)
    first = OptunaHPOTuner(LogRegModel, storage, "resumed", 42, {}, compatibility="same")
    first.optimize(X, y, n_trials=2, timeout=120, cv_kwargs=CV_KWARGS)
    resumed = OptunaHPOTuner(LogRegModel, storage, "resumed", 42, {}, resume=True, compatibility="same")
    resumed.optimize(X, y, n_trials=2, timeout=120, cv_kwargs=CV_KWARGS)
    assert [trial.params for trial in resumed.study.trials] == [trial.params for trial in uninterrupted.study.trials]


def test_configured_search_space_and_explicit_resume(tmp_path, synth, monkeypatch):
    X, y = features(synth), synth["TARGET"]
    monkeypatch.setattr(LogRegModel, 'cross_validate',
                        lambda self, *args, **kwargs: CVResult(None, [], [self.params['C']], []))
    storage = f"sqlite:///{tmp_path}/studies.db"
    space = {'C': {'type': 'categorical', 'choices': [0.2, 0.4]}}
    tuner = OptunaHPOTuner(LogRegModel, storage, 'configured', 42, {}, compatibility='same', search_space=space)
    result = tuner.optimize(X, y, n_trials=2, timeout=30, cv_kwargs=CV_KWARGS)
    assert result['C'] in [0.2, 0.4]
    resumed = OptunaHPOTuner(LogRegModel, storage, 'configured', 42, {}, resume=True,
                            compatibility='same', search_space=space)
    resumed.optimize(X, y, n_trials=1, timeout=30, cv_kwargs=CV_KWARGS)
    assert len(resumed.study.trials) == 3
    assert all(trial.params['C'] in [0.2, 0.4] for trial in resumed.study.trials)


def test_parallel_studies_initialize_fresh_storage(tmp_path):
    storage = f"sqlite:///{tmp_path / 'studies.db'}"
    barrier = threading.Barrier(2)

    def create(index):
        barrier.wait()
        return OptunaHPOTuner(LogRegModel, storage, f'study-{index}', 42, {}).study.study_name

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert set(pool.map(create, range(2))) == {'study-0', 'study-1'}


@pytest.mark.parametrize(('use_uri_alias', 'different_tmpdir'), [(False, False), (True, True)])
def test_parallel_processes_initialize_fresh_storage(tmp_path, use_uri_alias, different_tmpdir):
    if different_tmpdir and os.name != 'posix':
        pytest.skip('Shared lock directory across TMPDIR values is specific to POSIX')
    database = tmp_path / 'studies.db'
    storage = f"sqlite:///{database}"
    alternative = f'sqlite:///file:{database}?uri=true' if use_uri_alias else storage
    code = '''import sys
from src.models.logreg_model import LogRegModel
from src.models.tuner import OptunaHPOTuner
print('ready', flush=True)
sys.stdin.readline()
OptunaHPOTuner(LogRegModel, sys.argv[1], sys.argv[2], 42, {})
'''
    processes = []
    for index, uri in enumerate((storage, alternative)):
        temporary = tmp_path / f'temp-{index}'
        temporary.mkdir()
        env = dict(os.environ, TMPDIR=str(temporary)) if different_tmpdir else os.environ.copy()
        processes.append(subprocess.Popen(
            [sys.executable, '-c', code, uri, f'study-{index}'], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ))
    try:
        assert all(process.stdout.readline().strip() == 'ready' for process in processes)
        for process in processes:
            process.stdin.write('\n')
            process.stdin.flush()
        for process in processes:
            _, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
