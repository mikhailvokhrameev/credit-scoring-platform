# Internal scoring service

Python 3.10, independent uv environment; `credit-scoring-mlops` is installed as a local **package** from `../../mlops`. Serving never fits or trains models.

```sh
uv sync
SERVING_RELEASE_MANIFEST=/trusted/releases/release.json uv run uvicorn app.main:app --host 0.0.0.0 --port 8001
uv run pytest -q
```

`SERVING_RELEASE_MANIFEST` is operator configuration, never HTTP input. `SERVING_RELOAD_SECONDS` is the polling interval (default 1 second). Keep the service on the internal application network. `/health/live` stays available without a valid release; `/health/ready` returns 503 until every model and demonstration view is validated. An invalid replacement is logged and the last valid release keeps serving.

The [OpenAPI contract](../../contracts/serving.openapi.json) describes all seven operations. There are no upload/delete/promotion HTTP endpoints. Models require exact registered versions, never aliases or URIs. Scenarios preserve omitted fields and clear explicit nulls, accept negative raw `DAYS_*` values, and retain historical aggregates. Snapshot dtypes are checked exactly; scenario values may widen trained integer features to float to preserve nulls and fractional numeric values without truncation. Feature names and order remain exact. Money uses Home Credit units. MLOps ModelExplainer computes SHAP from the same selected features as prediction; `output_space` declares log-odds or probability. Log-odds contributions must never be displayed as probability percentage points.

## Trusted release manifest v1

The [release schema](../../contracts/release-manifest.schema.json) is the producer contract for release/deployment tooling.

```json
{
  "release_version": 1,
  "release_id": "approved-2026-11-08",
  "default": {"registered_name": "credit_scoring_lgbm", "version": "3"},
  "models": [{
    "registered_name": "credit_scoring_lgbm", "version": "3",
    "run_id": "exact-mlflow-run-id",
    "bundle": "payloads/lgbm-3/bundle",
    "bundle_checksum": "<sha256 of bundle/manifest.json bytes>",
    "snapshot": "payloads/lgbm-3/snapshot",
    "snapshot_checksum": "<sha256 of snapshot/manifest.json bytes>",
    "snapshot_id": "common-raw-history-cohort-id"
  }]
}
```

Paths are relative to the manifest directory and must remain inside it, including resolved symlinks. URI schemes, absolute paths and parent traversal fail validation. SHA-256 values use lowercase hex. A bundle manifest binds every required payload. A snapshot manifest uses the Task 7 format and binds all three parquet files. The trusted release manifest anchors both manifest hashes; payload hashes are verified before deserialization. Run ID, feature/preprocessing identities, ordered dtypes and recomputed snapshot features must agree with the bundle. TARGET, duplicate/invalid IDs and incomplete application schemas prevent readiness.

A shared `snapshot_id` names **one byte-identical application/history cohort**, with separate per-model features and schema/preprocessing identities. The producer should derive the common ID from raw/history payload checksums and reuse those raw/history files for comparisons. The reader verifies cohort equality within a release. Different cohorts need distinct IDs; each model may have a different feature_set_id.

## Activation protocol

1. Export approved bundles and snapshots into a new immutable directory beneath the trusted manifest directory using the MLOps task 6/7 exporters.
2. Build the manifest with exact versions/runs and SHA-256 of each bundle/snapshot manifest. Default must appear in the approved catalog.
3. Write JSON to a temporary sibling file, flush/fsync as required by the filesystem, and atomically replace the active manifest using `os.replace`. Never modify referenced payloads in place.
4. The watcher loads and validates the complete candidate in a background thread, then swaps one release reference. Requests capture their release once and finish on that exact bundle/snapshot. Bundle cache key: `(registered_name, version, bundle_checksum)`. Retired bundles leave the cache and remain alive while old requests reference them.

Checksums detect corruption and do not authenticate publishers. Only the deployment operator may write the artifact tree and manifest. Payload immutability is required: the watcher responds to changed manifest bytes rather than continuously rescanning unchanged payloads. Serving never resolves MLflow aliases/network URIs or falls back to another model. Real-data training and release production are separate pipeline tasks.

Refresh committed contracts from this directory:

```sh
uv run python -c 'import json; from pathlib import Path; from app.main import app; from app.registry import ReleaseManifest; Path("../../contracts/serving.openapi.json").write_text(json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"); Path("../../contracts/release-manifest.schema.json").write_text(json.dumps(ReleaseManifest.model_json_schema(), indent=2, sort_keys=True) + "\n")'
```

## Inference diagnostics

Each prediction writes a JSON diagnostic event to the serving log with a generated
`request_id` (also returned in `X-Request-ID`), release, model version, snapshot,
latency and error type. It does not contain client IDs, feature values or exception
messages. Compose persists successful inference observations in the
`inference_observations` volume. By default only probabilities and identities are
collected. To collect specific numeric scenario features, set for example
`INFERENCE_MONITOR_FEATURES=AMT_CREDIT,EXT_SOURCE_1` in the root `.env` and
recreate the serving container. These values are retained in the observations
volume; choose the permitted features and retention policy for the environment.
Only configured, supported numeric scenario fields are recorded.

Compare observations before and from a timezone-aware split instant, for one exact
model and snapshot (both periods must contain data):

```sh
docker compose exec serving python -m src.monitoring.inference_report \
  /monitoring/observations.jsonl --model credit_scoring_logreg --version 1 \
  --snapshot SNAPSHOT_ID --split 2026-01-01T00:00:00+00:00 \
  --features AMT_CREDIT,EXT_SOURCE_1
```

The JSON output contains fixed probability histograms and per-feature PSI, using
prior inference observations as the reference. It does not read training or
holdout data or change the active release. Features must have been collected for
all matching observations; omit `--features` for a prediction-only report.
