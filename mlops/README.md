# Credit Scoring MLOps

The MLOps component of [Credit Scoring Platform](../README.md) takes Home Credit Default Risk data through preparation, training, evaluation, model registration, and release packaging for [Credit Risk Sandbox](../apps/credit-risk-sandbox/README.md).

<!-- Screenshot: insert the current DVC DAG or an MLflow run comparison with the evaluation split visible. -->

## Pipeline

| Stage | What it produces |
| --- | --- |
| Prepare and split | Parquet caches, a stratified holdout by borrower ID, and a split manifest |
| Build feature inputs | Application partitions and reusable history tables for borrower-level aggregation. The application-only path provides a baseline for studying the value of auxiliary tables. |
| Fit and tune | Logistic Regression, LightGBM, XGBoost, or CatBoost. Optuna searches hyperparameters using cross-validation. Fitted preprocessing and feature selection are scoped to training data within each fold. |
| Evaluate | Out-of-fold metrics for research and model selection. Fixed candidates can be evaluated on the reserved holdout with discrimination, calibration, business loss, and fairness metrics. SHAP reports explain model behavior. |
| Track and register | MLflow runs record configurations, metrics, and artifacts. The public DVC training target verifies that its bundle corresponds to a registered version. |
| Gate and release | A holdout performance and fairness gate controls champion promotion. Release tooling assembles exact registered versions, fitted preprocessing bundles, and demo snapshots for serving. |

Pipeline stages are declared in [`dvc.yaml`](dvc.yaml). Defaults for splits, folds, thresholds, costs, and training are in [`params.yaml`](params.yaml). See the [dataset datasheet](docs/datasheet.md) and [model card](docs/model_card.md) for data provenance and evaluation details.

## Start with synthetic data

Install uv and Python 3.10. From the repository root:

```sh
make smoke
make check-mlops
```

The smoke test exercises training on synthetic data without Kaggle, Django, or a separately running tracking server. For a synthetic release you can score in the browser, follow the [web demo](../apps/credit-risk-sandbox/README.md#run-a-scored-demo).

## Prepare and train on Home Credit data

Get the CSV files from [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) after accepting the competition terms. Place them in `mlops/data/raw/`. A Git clone does not include the dataset or trained models. DVC uses a local cache.

From the repository root, start the tracking infrastructure, then inspect the pipeline from `mlops/`:

```sh
make infra-up
cd mlops
uv sync --locked --group dev
uv run --locked dvc dag
```

Check that the raw dataset matches [the tracked DVC data version](data/raw.dvc) before reproducing the pipeline. When reproducing an existing evaluation, restore its retained `data/processed/holdout_ids.json` from private storage and verify its SHA-256 against the evaluation record before and after preparation. Stop if the split file is missing or its checksum differs. Record any newly generated split as a separate evaluation protocol.

Prepare the full-feature and application-only inputs:

```sh
uv run --locked dvc repro features features_base
```

To fit and verify one model against the local tracking server:

```sh
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run --locked dvc repro train@lgbm
```

The other targets are `train@logreg`, `train@xgb`, and `train@catboost`. From the repository root, `make train-all` runs all four against the local tracking stack. Open [MLflow](http://127.0.0.1:5000) to inspect runs. Update the tracking URL if you changed the published port.

For a direct GPU run, use the same prepared data and tracking server. From `mlops/`:

```sh
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
uv run --locked python -m src.models.train --model xgb --device gpu --dvc-outputs
```

XGBoost and CatBoost require a compatible CUDA host. LightGBM's GPU backend requires an OpenCL-enabled build and runtime. Logistic Regression runs on CPU. After a successful direct run, use `uv run --locked dvc commit --force fit@xgb` to record the outputs for that example. Re-running the CPU DVC training target can retrain the model.

Each `train@<model>` always verifies registration, even when DVC restores its `fit@<model>` dependency from cache. If the run or matching model version is missing from the target registry, run `dvc repro fit@<model> --force` against that registry before retrying verification.

## Run and compare controlled experiments

The named experiment CLI supports research runs that use cross-validation and out-of-fold predictions without reading the holdout or test partitions. From `mlops/`, using prepared data:

```sh
uv run --locked python -m src.models.experiment configs/research-logreg.yaml \
  --data-version "$(uv run --locked python -c 'from pathlib import Path; from src.models.experiment import data_version; print(data_version(Path("data")))')"
```

The CLI verifies the prepared data fingerprint and split manifest, logs the effective configuration to MLflow, and writes isolated results to `artifacts/runs/<run_id>/`. Optional settings include device, trial budget, and timeout. Use `--resume-study` with a compatible Optuna study. To evaluate a fixed candidate, use [the candidate configuration](configs/candidate-logreg.yaml) as a template with fixed model parameters, zero HPO trials, and a fixed threshold, then compute the data fingerprint with `research=False`. Use a fresh evaluation protocol if holdout results informed a later change.

Research runs also log `final_oof_fairness_*` metrics and per-group tables in `oof_guardrails/` for age and gender at the OOF business threshold. These are exploratory training-data diagnostics: the threshold is chosen on the same OOF predictions, so they are not independent fairness evidence and cannot approve a release.

For HPO, remove `fixed_params`, set `params.hpo.trials` to a positive number, and supply `search_space`, for example `C: {type: float, low: 0.0001, high: 10.0, log: true}`. New runs create new studies; use `--resume-study STUDY_NAME` to resume a compatible study. The study name is shown in the logs. Study compatibility includes training data, folds, feature preparation, model, device and search space; budgets may change. Parallel local processes coordinate first-time SQLite initialization for Optuna and MLflow; each new run still creates its own study and run ID.

Compare saved evaluation runs by their MLflow IDs:

```sh
uv run --locked python -m src.evaluation.compare_runs RUN_ID_A RUN_ID_B --output comparison.json
```

Pass the run IDs that own the metrics, such as the final evaluation child for a full-feature run. Set `MLFLOW_TRACKING_URI` to the tracking store that contains them. The report surfaces differences in data, splits, evaluation protocol, and cost assumptions. Its out-of-fold business-loss rankings group comparable runs. Missing metrics are represented as `null`.

## Promote and publish

The promotion CLI checks challenger holdout ROC-AUC against the current champion within the configured tolerance, and checks minimum disparate impact against the configured fairness floor. Missing or non-finite gate metrics fail the gate.

From `mlops/`, using the same MLflow tracking server, gate a challenger and assemble an inactive release from an approved exact registry version:

```sh
uv run --locked python -m src.models.promote --model lgbm
uv run --locked python -m src.models.release --release-id review \
  --model-version credit_scoring_lgbm 1
```

Replace the example version with the approved version. Repeat `--model-version` for each additional version. The first selected version anchors the comparable out-of-fold protocol used to rank the default. Inspect `artifacts/releases/review/release.json` from the repository root and verify the included versions, run IDs, bundles, and snapshots. Activate the checked release from the repository root:

```sh
make deploy-models RELEASE_ID=your-checked-release-id
```

The [manifest contract](../contracts/release-manifest.schema.json) binds each exact registered version and run ID to a bundle and snapshot. FastAPI serving reads the active release and uses the frozen feature schema and preprocessing for predictions. After activation, check serving readiness and model availability in the app. To roll back from the repository root, run `python3 scripts/host_environment.py release --rollback`. See the [serving guide](../services/serving/README.md) for activation behavior and inference monitoring.

## Explore the implementation

- [Feature engineering](src/features/), [training and registration](src/models/), [evaluation](src/evaluation/), and [monitoring](src/monitoring/)
- [Exploratory analysis](notebooks/01_EDA.ipynb) and [model interpretation](notebooks/04_interpretation.ipynb)
- [CI workflow](../.github/workflows/ci.yml) and [local development guide](../docs/local-development.md)

For research runs, set `threshold_strategy: fairness_constrained` in the experiment YAML to minimize OOF business loss among single thresholds with age and gender disparate impact of at least 0.85. The default `business_loss` strategy remains available. Groups below `fairness.min_group_size` are excluded; each attribute needs at least two eligible groups and a defined DI. If no threshold qualifies, the command fails and records the reason in `thresholds.json` and MLflow. The selected threshold and OOF fairness results do not replace holdout evaluation.
