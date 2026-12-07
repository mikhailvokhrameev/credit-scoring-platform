"""Exercise the public DVC target without running a model-training job."""
import os
import shutil
import subprocess
import sys

import yaml

from src.config import ROOT


def test_target_verifies_registration_after_fit_cache_restore(tmp_path):
    env = dict(os.environ, DVC_NO_ANALYTICS='1', DVC_SITE_CACHE_DIR=str(tmp_path / 'site-cache'))
    dvc = [sys.executable, '-m', 'dvc']
    subprocess.run([*dvc, 'init', '--no-scm'], cwd=tmp_path, env=env, check=True, capture_output=True)
    stages = yaml.safe_load((ROOT / 'dvc.yaml').read_text())['stages']
    fit = stages['fit']['do']
    train = stages['train']['do']
    assert train.get('always_changed') is True
    assert 'artifacts/${item}_model/bundle' in train['deps']
    helper = tmp_path / 'stage.py'
    helper.write_text('''from pathlib import Path
import sys
bundle = Path('artifacts/logreg_model/bundle')
if sys.argv[1] == 'fit':
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / 'run').write_text('recorded-run')
    count = Path('fit_count')
    count.write_text(str(int(count.read_text()) + 1 if count.exists() else 1))
elif not Path('registered').exists():
    raise SystemExit('run missing in target MLflow')
''')
    fit['cmd'] = f'{sys.executable} stage.py fit'
    fit.pop('params', None)
    fit.pop('metrics', None)
    fit['deps'] = ['stage.py']
    fit['outs'] = ['artifacts/${item}_model/bundle']
    train['cmd'] = f'{sys.executable} stage.py verify'
    train.pop('params', None)
    train['deps'] = ['artifacts/${item}_model/bundle', 'stage.py']
    for name in ('fit', 'train'):
        stages[name]['foreach'] = ['logreg']
    (tmp_path / 'dvc.yaml').write_text(yaml.safe_dump({'stages': {'fit': stages['fit'], 'train': stages['train']}}))
    (tmp_path / 'registered').touch()
    subprocess.run([*dvc, 'repro', 'train@logreg'], cwd=tmp_path, env=env, check=True, capture_output=True)
    (tmp_path / 'registered').unlink()
    shutil.rmtree(tmp_path / 'artifacts/logreg_model/bundle')
    result = subprocess.run([*dvc, 'repro', 'train@logreg'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'run missing in target MLflow' in result.stderr + result.stdout
    assert (tmp_path / 'fit_count').read_text() == '1'
