"""Read-only smoke for a running, initially empty platform stack; never removes volumes."""
import subprocess
import urllib.request
import urllib.error
import os

from host_environment import host_environment

os.environ.update(host_environment())


def compose(*args):
    subprocess.run(["docker", "compose", *args], check=True)


compose("exec", "-T", "backend", "python", "manage.py", "migrate", "--check")
compose("exec", "-T", "backend", "python", "manage.py", "shell", "-c",
        "from api.models import User, Experiment; assert User.objects.count() == 0; assert Experiment.objects.count() == 0")
compose("exec", "-T", "serving", "python", "-c", """
import urllib.request, urllib.error
assert urllib.request.urlopen('http://localhost:8000/health/live').status == 200
try:
    urllib.request.urlopen('http://localhost:8000/health/ready')
except urllib.error.HTTPError as exc:
    assert exc.code == 503
else:
    raise AssertionError('Expected no-release readiness 503; use this smoke on a fresh stack')
""")
try:
    urllib.request.urlopen(f"http://127.0.0.1:{os.getenv('BACKEND_PORT', '8000')}/api/models/", timeout=10)
except urllib.error.HTTPError as exc:
    assert exc.code == 503
else:
    raise AssertionError("Django must expose serving unavailability without a release")
for name, default, path in [("MLFLOW_PORT", "5000", "/health"), ("FRONTEND_PORT", "5173", "/")]:
    with urllib.request.urlopen(f"http://127.0.0.1:{os.getenv(name, default)}{path}", timeout=10) as response:
        assert response.status == 200
print("Fresh-stack smoke passed: migrations, empty database, live services, no-release readiness 503")
