"""Concurrent first use of a local MLflow store must not race its schema setup."""
import os
import subprocess
import sys

from src.config import ROOT


def test_parallel_processes_initialize_fresh_mlflow_store(tmp_path):
    uri = f'sqlite:///{tmp_path / "mlflow.db"}'
    code = '''import sys
from src.models.train import initialize_tracking
print('ready', flush=True)
sys.stdin.readline()
initialize_tracking(sys.argv[1], 'parallel')
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT), MLFLOW_DISABLE_AGENT_HINT='1')
    processes = [
        subprocess.Popen([sys.executable, '-c', code, uri], cwd=tmp_path, env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    try:
        assert all(process.stdout.readline().strip() == 'ready' for process in processes)
        for process in processes:
            process.stdin.write('\n')
            process.stdin.flush()
        for process in processes:
            _, stderr = process.communicate(timeout=90)
            assert process.returncode == 0, stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
