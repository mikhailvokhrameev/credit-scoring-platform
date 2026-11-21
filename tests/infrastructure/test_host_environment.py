"""Compose itself parses dotenv; these checks require Docker CLI, not its daemon."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class HostEnvironmentTest(unittest.TestCase):
    def test_release_local_tracking_uses_existing_database(self):
        spec = importlib.util.spec_from_file_location('host_environment', ROOT / 'scripts/host_environment.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'mlops').mkdir()
            database = root / 'mlops' / 'mlflow.db'
            with patch.object(module, 'ROOT', root), patch.object(module, 'host_environment', return_value={}), \
                    patch.object(module.subprocess, 'run') as run:
                with self.assertRaises(FileNotFoundError):
                    module.release(['--release-id', 'example'], local_mlflow=True)
                database.touch()
                module.release(['--release-id', 'example'], local_mlflow=True)
                self.assertEqual(run.call_args.kwargs['env']['MLFLOW_TRACKING_URI'], f'sqlite:///{database}')
                self.assertIn('--release-id', run.call_args.args[0])

    def test_release_defaults_to_compose_tracking_uri(self):
        spec = importlib.util.spec_from_file_location('host_environment', ROOT / 'scripts/host_environment.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(module, 'host_environment', return_value={'MLFLOW_TRACKING_URI': 'http://mlflow:5000'}), \
                patch.object(module.subprocess, 'run') as run:
            module.release(['--release-id', 'example'])
            self.assertEqual(run.call_args.kwargs['env']['MLFLOW_TRACKING_URI'], 'http://mlflow:5000')

    def resolve(self, text, overrides=None):
        path = ROOT / 'scripts' / 'host_environment.py'
        self.assertTrue(path.exists(), 'Shared Compose host environment loader is missing')
        spec = importlib.util.spec_from_file_location('host_environment', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / '.env').write_text(text)
            with patch.dict(os.environ, {"PATH": os.environ["PATH"], **(overrides or {})}, clear=True):
                return module.host_environment(project)

    def test_nondefault_dotenv_ports_derive_tracking_uri_without_executing_values(self):
        result = self.resolve("BACKEND_PORT=18080\nFRONTEND_PORT=15173\nMLFLOW_PORT=15000\nSECRET_KEY='$(exit 91)'\n")
        self.assertEqual(result['BACKEND_PORT'], '18080')
        self.assertEqual(result['FRONTEND_PORT'], '15173')
        self.assertEqual(result['MLFLOW_TRACKING_URI'], 'http://127.0.0.1:15000')

    def test_shell_port_and_explicit_tracking_uri_override_dotenv(self):
        result = self.resolve('MLFLOW_PORT=15000\nBACKEND_PORT=18080\nMLFLOW_TRACKING_URI=http://dotenv:5000\n',
                              {'MLFLOW_PORT': '25000', 'BACKEND_PORT': '28080',
                               'MLFLOW_TRACKING_URI': 'http://shell:5000'})
        self.assertEqual(result['BACKEND_PORT'], '28080')
        self.assertEqual(result['MLFLOW_TRACKING_URI'], 'http://shell:5000')

    def test_explicit_dotenv_tracking_uri_is_preserved(self):
        result = self.resolve("MLFLOW_PORT=15000\nMLFLOW_TRACKING_URI='http://tracking-host:16000'\n")
        self.assertEqual(result['MLFLOW_TRACKING_URI'], 'http://tracking-host:16000')

    def test_shell_port_drives_derived_tracking_uri(self):
        result = self.resolve('MLFLOW_PORT=15000\n', {'MLFLOW_PORT': '25000'})
        self.assertEqual(result['MLFLOW_TRACKING_URI'], 'http://127.0.0.1:25000')

    def test_training_subprocess_receives_resolved_tracking_uri(self):
        import subprocess
        spec = importlib.util.spec_from_file_location('host_environment', ROOT / 'scripts/host_environment.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        actual_run = subprocess.run
        training_calls = []

        def run(command, **kwargs):
            if command[0] == 'uv':
                training_calls.append(kwargs)
                return subprocess.CompletedProcess(command, 0)
            return actual_run(command, **kwargs)

        with patch.dict(os.environ, {'MLFLOW_TRACKING_URI': 'http://explicit-training:15000'}):
            with patch.object(module.subprocess, 'run', side_effect=run):
                module.train_all()
        self.assertEqual(len(training_calls), 1)
        self.assertEqual(training_calls[0]['env']['MLFLOW_TRACKING_URI'], 'http://explicit-training:15000')
        self.assertEqual(training_calls[0]['cwd'], ROOT / 'mlops')


if __name__ == '__main__':
    unittest.main()
