# Local platform

From the repository root, copy `.env.example` to `.env` and adjust ports/passwords.
Use `make infra-up`, then `make up`. The namespace is fixed to
`credit-scoring-platform`; the legacy LoanSight Compose file is not used.
Frontend: http://127.0.0.1:5173; backend: http://127.0.0.1:8000;
MLflow: http://127.0.0.1:5000; PostgreSQL: 127.0.0.1:55432.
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
MLflow health and frontend. Run before creating users or activating a release.
It is not yet the synthetic end-to-end model integration planned for Task 13.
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
`make deploy-models RELEASE_ID=<new-id>` assembles approved model versions and
atomically activates a validated release. The first real cycle remains pending;
follow [the GPU handoff](training/gpu-handoff.md), including the missing retained
holdout stop condition, before training or deployment.
The serving mount is `artifacts/releases` (read-only); it expects
`active/release.json` and its referenced bundles/snapshots in this tree. A missing
release is a supported initial state: serving liveness is 200, readiness is 503,
and Django reports model unavailability. Never substitute historical models.

If training used the local `mlops/mlflow.db` registry, use
`make deploy-models RELEASE_ID=<new-id> LOCAL_MLFLOW=1` instead. The database
and its run artifacts must be present on the host. The release ID must be new;
the command assembles and activates the release, then `make up` starts the app.
