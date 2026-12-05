# Credit scoring platform

## Run LoanSight locally

With Docker and the Compose plugin running, start the stack from the repository root.

```sh
make up
```

Open **http://127.0.0.1:5173**. Django listens on port `8000`, MLflow on
`5000`, and PostgreSQL on `55432`. The browser uses `/api` on the frontend
origin, and Vite forwards requests to Django inside Compose.

To change the published ports before starting, copy `.env.example` to `.env`
in the repository root and edit `FRONTEND_PORT`, `BACKEND_PORT`, `MLFLOW_PORT`,
and `POSTGRES_PORT`. Open the URL with the configured frontend port.

If another checkout already uses the default Compose project, set
`COMPOSE_PROJECT_NAME=loansight-local` to an unused name in this copy's `.env`
to create a separate set of volumes.

On the first start, Compose creates empty database volumes and applies Django
migrations. Raw data and model artifacts are optional for startup. Scoring
becomes available after a model release is activated. Run `make integration`
on the fresh stack to verify the API, including the route through Vite. Run
`make down` to stop the stack and retain its volumes.

See [local development](docs/local-development.md) for a custom-port example
and the training and release workflow.

## Component checks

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

### Сквозная проверка на синтетических данных

В CI задача `fresh-stack` обучает логистическую регрессию на синтетической
выборке, регистрирует её в MLflow, проверяет и активирует релиз, затем проходит
вход и расчёт через Playwright с настоящими сервисами. Для небольшой фикстуры
порог fairness gate установлен равным 0.75; обычная конфигурация не меняется.
Данные Home Credit и готовые модели для этой проверки не нужны.
