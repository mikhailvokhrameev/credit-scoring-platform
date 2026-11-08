"""Resolve host endpoints using Compose's own dotenv parser and shell precedence."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def host_environment(project_directory=ROOT):
    result = subprocess.run(
        ['docker', 'compose', '--project-directory', str(project_directory),
         '-f', str(ROOT / 'compose.yaml'), 'config', '--format', 'json'],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)['x-host-environment']


def train_all():
    environment = {**os.environ, **host_environment()}
    subprocess.run(
        ['uv', 'run', '--locked', 'dvc', 'repro',
         'train@logreg', 'train@lgbm', 'train@xgb', 'train@catboost'],
        cwd=ROOT / 'mlops', env=environment, check=True,
    )


if __name__ == '__main__':
    train_all()
