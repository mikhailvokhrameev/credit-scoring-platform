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
def catalog_unavailable(port):
    url = f"http://127.0.0.1:{port}/api/models/"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            raise AssertionError(f"Expected HTTP 503 at {url}, got {response.status}")
    except urllib.error.HTTPError as exc:
        with exc:
            assert exc.code == 503, f"Expected HTTP 503 at {url}, got {exc.code}"
            assert exc.headers.get_content_type() == "application/json", url
            return exc.read()


direct_catalog = catalog_unavailable(os.environ["BACKEND_PORT"])
assert catalog_unavailable(os.environ["FRONTEND_PORT"]) == direct_catalog
for name, default, path in [("MLFLOW_PORT", "5000", "/health"), ("FRONTEND_PORT", "5173", "/")]:
    with urllib.request.urlopen(f"http://127.0.0.1:{os.getenv(name, default)}{path}", timeout=10) as response:
        assert response.status == 200
print("Fresh-stack smoke passed: migrations, empty database, live services, and matching direct and proxied catalog responses")
