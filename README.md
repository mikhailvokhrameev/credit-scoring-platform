# Credit scoring platform

Independent component environments are intentional: MLOps uses Python 3.10;
LoanSight backend uses Python 3.11; frontend uses Node 22.22.0 (`.nvmrc`).
Install uv, and select the frontend Node version with `nvm use` in its directory.

From the repository root:

```sh
make check-mlops
make check-backend
make check-frontend
make smoke
```

MLOps checks and synthetic smoke tests need no Django, PostgreSQL, serving app,
raw datasets or trained artifacts. All MLOps commands execute inside `mlops/`,
where `params.yaml`, `.dvc` and the independently locked Python environment live:

```sh
cd mlops
uv sync --locked
uv run --locked python -m src.models.train --help
uv run --locked dvc dag
```

Backend keeps the original dependency requirements in `pyproject.toml` and its own
`uv.lock`. `requirements.txt` is retained as the original migration reference;
use `uv add` for future dependency changes. The resolver constrains PyArrow below
26 because its NumPy 2 runtime requirement conflicts with the original `numpy<2`. Tests need a disposable PostgreSQL 15
server at localhost:5433 (user/password `postgres`, database `loansight_test`),
as defined in `loan_sight/settings_test.py`. CI provisions this service separately.
The check target sets a test-only SECRET_KEY; production requires its own environment.
No historical database is imported by these check commands.

Frontend checks use `npm ci` and the committed package lock. Docker uses the same
Node version; backend Docker dependencies are installed with `uv sync --locked`.
Run `docker compose` from `apps/loansight/` for the existing development stack.
