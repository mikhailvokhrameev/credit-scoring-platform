"""Resolve host endpoints using Compose's own dotenv parser and shell precedence."""
import json
import os
from pathlib import Path
import subprocess
import sys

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


def release(args, *, local_mlflow=False):
    environment = {**os.environ, **host_environment()}
    if local_mlflow:
        database = ROOT / 'mlops' / 'mlflow.db'
        if not database.is_file():
            raise FileNotFoundError(f'Local MLflow database not found: {database}')
        environment['MLFLOW_TRACKING_URI'] = f'sqlite:///{database}'
    subprocess.run(
        ['uv', 'run', '--locked', 'python', '-m', 'src.models.release', *args],
        cwd=ROOT / 'mlops', env=environment, check=True,
    )


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'release':
        args = sys.argv[2:]
        local_mlflow = '--local-mlflow' in args
        release([arg for arg in args if arg != '--local-mlflow'], local_mlflow=local_mlflow)
    else:
        train_all()
