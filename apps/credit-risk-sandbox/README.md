# Credit Risk Sandbox

Credit Risk Sandbox is the web service in [Credit Scoring Platform](../../README.md). It lets you investigate predictions from released credit-scoring models on prepared borrower profiles.

<!-- Screenshot: insert the current Sandbox with a profile, two exact model versions, and a completed what-if comparison. -->

## Experiment workflow

1. Open the **Sandbox** and select a demo profile from the active release.
2. Select a model version, or compare two versions on the same profile.
3. Inspect the probability of default and the local SHAP contributions for each prediction. Model-to-model probability differences are expressed in percentage points. SHAP contributions use the model output space declared by serving, such as log-odds.
4. Edit supported application inputs and rerun to see how the prediction changes relative to the original profile. The scenario retains the profile's historical aggregates.
5. Reopen a saved experiment to review the result and restore its settings. The **Models** page lists the released versions and exposes available model metrics.

The application uses a shared local workspace. The model catalog and experiment history are available to anyone who can access that deployment. Experiments persist in PostgreSQL across restarts. Release publication is an operator action.

<!-- Screenshot: insert the current Models page showing released versions and available metrics. -->
<!-- Screenshot: insert a saved experiment with the profile, model versions, and scenario settings. -->

## Start the web service

With Docker and the Compose plugin running, execute these commands from the repository root:

```sh
make up
make integration
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Run the integration check on a fresh stack before activating a release or creating users. An empty model catalog is expected until a release is active. Run `make down` to stop the stack and retain its volumes.

| Surface | Default address |
| --- | --- |
| React frontend | `http://127.0.0.1:5173` |
| Django API | `http://127.0.0.1:8000/api/` |
| MLflow | `http://127.0.0.1:5000` |
| PostgreSQL | `127.0.0.1:55432` |
| FastAPI serving | Internal Compose network |

See [local development](../../docs/local-development.md) for port overrides and isolated Compose projects.

## Run a scored demo

Use a fresh checkout with an empty `artifacts/releases` directory and the stack started above. The release script activates the release in the supplied directory. The demo needs uv and Python 3.10.

From the repository root:

```sh
cd mlops
uv sync --locked --group dev
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run --locked python -m scripts.synthetic_release \
  --two-versions --output-dir ../artifacts/releases
```

Open [the Sandbox](http://127.0.0.1:5173/sandbox), choose a demo profile, and compare the two released LightGBM versions. Change an input, run the comparison again, then reopen it from history. The demo uses synthetic data. Changing the published MLflow port requires updating `MLFLOW_TRACKING_URI` in the command.

## Architecture

- [React, Vite, and Recharts](frontend/) render the workspace. The browser sends requests to Django through Vite's same-origin `/api` proxy.
- [Django REST Framework](backend/) exposes the profile, model, scoring, and experiment endpoints. PostgreSQL stores experiment history.
- [FastAPI serving](../../services/serving/README.md) loads the active release and scores exact registered versions with their fitted preprocessing. It validates the release contents before serving predictions and produces local SHAP explanations.
- The [MLOps pipeline](../../mlops/README.md) trains and tracks models separately. The [release manifest](../../contracts/release-manifest.schema.json) connects each exact model version and run to its bundle and demonstration snapshot.

## Development and verification

The frontend targets Node 22.22.0 via [`.nvmrc`](frontend/.nvmrc). The backend uses Python 3.11 and uv. From the repository root:

```sh
make check-backend
make check-frontend
```

The [local development guide](../../docs/local-development.md) includes the Playwright test for comparing two models, repeating a scenario, and restoring it from history against the running stack. For release validation and inference diagnostics, see the [serving guide](../../services/serving/README.md).
