# Local platform

Run `make up` from the repository root. The default Compose project is
`credit-scoring-platform`. Open the frontend at http://127.0.0.1:5173.
Django is available at http://127.0.0.1:8000, MLflow at http://127.0.0.1:5000,
and PostgreSQL at `127.0.0.1:55432`. `make infra-up` starts just PostgreSQL
and MLflow for training.

To customize the published ports, copy the root `.env.example` to `.env` and
edit the values. For example:

```dotenv
FRONTEND_PORT=15173
BACKEND_PORT=18080
MLFLOW_PORT=15000
POSTGRES_PORT=55433
```

Start the stack with `make up` and open http://127.0.0.1:15173. The browser
sends requests to `/api` on that origin. The Vite proxy uses the Compose
service address `http://backend:8000` regardless of the published Django port.
When running Vite directly on the host, the proxy defaults to
`http://127.0.0.1:8000`. Set `BACKEND_PROXY_TARGET` to the host Django URL if
you changed its port.

Named volumes follow the Compose project name. If the default project already
exists, set `COMPOSE_PROJECT_NAME` in the root `.env` to an unused name for a
fresh database. Use distinct published ports when both projects run together.

Host training and smoke commands resolve the root `.env` through Docker Compose
itself (no shell sourcing); explicit shell variables take precedence. The host
tracking URI derives from `MLFLOW_PORT` unless `MLFLOW_TRACKING_URI` is explicitly
set. Changing ports in `.env` therefore updates both Compose and host commands.
All published ports bind loopback. Serving has no host port.

The first run creates fresh PostgreSQL and MLflow named volumes. Django applies
migrations only: no SQL dump, fixture, users or legacy experiments are imported.
MLflow metadata and HTTP-served artifacts have separate persistent volumes.
Host training uses `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`; container training
uses `http://mlflow:5000`. Artifacts use `mlflow-artifacts:/` so clients need no
shared filesystem paths. Historical MLflow files remain in the Task 1 backup at
`../credit-scoring-platform-backups/2026-11-07`, never attached to this server.

`make integration` is a read-only **fresh-stack infrastructure** smoke: migrations,
empty users/history, serving liveness and expected readiness 503 without a release,
MLflow health, frontend and identical catalog responses from Django directly
and through the frontend proxy. Run before creating users or activating a release.
`make down` stops this namespace without deleting any volumes. There is no
volume cleanup target. Subsequent starts retain all data.

Real training is a separate explicit action. Prepare Kaggle raw data and DVC
outputs as described in `mlops/README.md`; no DVC remote is configured.
`make train-all` runs the four existing DVC train targets on the host through uv,
using the new tracking server. The optional training profile also allows isolated
MLOps commands without starting the web stack, for example:

```sh
docker compose --profile training run --rm training python -m src.models.train --help
```

The profile mounts only the new copy's data/artifacts and starts MLflow, not Django.
Do not run a full training cycle as an infrastructure smoke.
For the synthetic end-to-end acceptance used by CI, start with a fresh Compose
project and an empty `artifacts/releases` directory, then run:

```sh
make up
make integration
cd mlops
uv sync --locked --group dev
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run --locked python -m scripts.synthetic_release --two-versions --output-dir ../artifacts/releases
cd ../apps/credit-risk-sandbox/frontend
npm ci
npx playwright install --with-deps chromium
E2E_BASE_URL=http://127.0.0.1:5173 npx playwright test e2e/what-if-real-stack.spec.js --grep "repeat and restore"
```

The command trains two fixed LightGBM configurations on synthetic data, gates
each registered version and activates a release containing both. The browser
test compares them twice and checks the saved settings in history. If using a
custom MLflow or frontend port, update the two URLs above accordingly. The
release command activates the synthetic release in the specified output directory;
use a fresh checkout to avoid replacing an existing active release.

`make deploy-models RELEASE_ID=<existing-id>` atomically activates an already
assembled and validated release. The first real cycle remains pending;
follow [the GPU handoff](training/gpu-handoff.md), including the missing retained
holdout stop condition, before training or deployment.
The serving mount is `artifacts/releases` (read-only); it expects
`active/release.json` and its referenced bundles/snapshots in this tree. A missing
release is a supported initial state: serving liveness is 200, readiness is 503,
and Django reports model unavailability. Never substitute historical models.

If training used the local `mlops/mlflow.db` registry, assemble the release using
`python3 scripts/host_environment.py release --local-mlflow --release-id <new-id>
--model-version <registered-name> <version>`. The database and its run artifacts
must be present on the host. Activate the checked release with
`make deploy-models RELEASE_ID=<new-id>`, then start the app with `make up`.
