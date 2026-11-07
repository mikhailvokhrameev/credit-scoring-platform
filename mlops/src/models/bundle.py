"""Complete, integrity-checked inference artifacts (trusted joblib inputs only)."""

import hashlib
import json
import math
import shutil
from pathlib import Path

import joblib
import numpy as np
from mlflow.tracking import MlflowClient

REQUIRED = (
    "model.joblib",
    "feature_builder.joblib",
    "selected_features.json",
    "preparation_fingerprint.txt",
    "shap_background.parquet",
    "schema.json",
    "thresholds.json",
    "preprocessing.json",
    "metadata.json",
)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _state(value):
    """Canonical fitted state, including encoder arrays and category mappings."""
    if isinstance(value, type):
        return {"type": value.__module__ + "." + value.__qualname__}
    if isinstance(value, np.dtype):
        return {"dtype": str(value)}
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "values": _state(value.tolist())}
    if isinstance(value, np.generic):
        return _state(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _state(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_state(v) for v in value]
    if hasattr(value, "__dict__"):
        return {"class": type(value).__module__ + "." + type(value).__qualname__, "state": _state(vars(value))}
    raise ValueError(f"Unsupported preprocessing state: {type(value)}")


def _preprocessing(builder):
    if not getattr(builder, "output_columns", None) or not getattr(builder, "application_columns", None):
        raise ValueError("Incomplete preprocessing: builder not fitted")
    if not hasattr(builder.app_preprocessor, "category_mappings"):
        raise ValueError("Incomplete preprocessing: application mappings missing")
    expected = {"bureau", "bureau_balance", "previous_application", "POS_CASH_balance", "credit_card_balance"}
    if not builder.base and set(builder.side) != expected:
        raise ValueError("Incomplete preprocessing: side table state missing")
    for transformer in builder.side.values():
        if any(
            not hasattr(transformer, field) for field in ("columns", "categories", "top", "encoder", "encoded_columns")
        ):
            raise ValueError("Incomplete preprocessing: side transformer not fitted")
        if transformer.categories and (transformer.encoder is None or not hasattr(transformer.encoder, "categories_")):
            raise ValueError("Incomplete preprocessing: side encoder not fitted")
    source = Path(__file__).parents[1]
    versions = {
        str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ("features", "data")
        for p in sorted((source / directory).glob("*.py"))
    }
    return {"transform_version": versions, "fitted_state": _state(builder)}


def _read(path):
    return json.loads(path.read_text())


def validate_bundle(bundle_dir: Path) -> dict:
    """Verify checksums before deserializing, then validate the inference contract."""
    path = Path(bundle_dir)
    try:
        manifest = _read(path / "manifest.json")
        if set(manifest) != set(REQUIRED):
            raise ValueError("Incomplete bundle manifest")
        for name in REQUIRED:
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != manifest[name]:
                raise ValueError(f"Bundle checksum mismatch: {name}")
        metadata, schema = _read(path / "metadata.json"), _read(path / "schema.json")
        selected = _read(path / "selected_features.json")
        wrapper = joblib.load(path / "model.joblib")
        builder = joblib.load(path / "feature_builder.joblib")
        preprocessing = _read(path / "preprocessing.json")
        if preprocessing != _preprocessing(builder):
            raise ValueError("Inconsistent preprocessing state or transformation version")
        names = [column["name"] for column in schema]
        if not names or len(set(names)) != len(names) or names != selected or names != wrapper.features_:
            raise ValueError("Inconsistent ordered feature schema")
        if not set(names).issubset(builder.output_columns):
            raise ValueError("Selected features absent from preprocessing output")
        if metadata["feature_set_id"] != _digest(schema) or metadata["preprocessing_id"] != _digest(preprocessing):
            raise ValueError("Inconsistent feature/preprocessing identity")
        thresholds = _read(path / "thresholds.json")
        threshold = thresholds.get("best_business_threshold")
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Missing or invalid business threshold")
        if not metadata["metrics"] or any(
            v is not None and not math.isfinite(v) for v in metadata["metrics"].values()
        ):
            raise ValueError("Missing or invalid metrics")
        if thresholds != metadata["thresholds"] or not metadata["provenance"]["run_id"]:
            raise ValueError("Inconsistent thresholds/provenance")
        import pandas as pd

        background = pd.read_parquet(path / "shap_background.parquet")
        if len(background) == 0 or list(background.columns) != names:
            raise ValueError("Invalid SHAP background schema")
        if [str(dtype) for dtype in background.dtypes] != [column["dtype"] for column in schema]:
            raise ValueError("Invalid SHAP background dtypes")
        return metadata
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Incomplete or invalid bundle: {exc}") from exc


def export_bundle(run_id: str, output_dir: Path, params: dict) -> Path:
    """Export only the final training run and log the validated bundle back to it."""
    import pandas as pd

    client = MlflowClient(tracking_uri=params["mlflow"]["tracking_uri"])
    run = client.get_run(run_id)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        state_dir = Path(client.download_artifacts(run_id, "inference_state", temporary))
        thresholds_path = Path(client.download_artifacts(run_id, "inference/thresholds.json", temporary))
        for name in REQUIRED[:5]:
            shutil.copyfile(state_dir / name, output_dir / name)
        shutil.copyfile(thresholds_path, output_dir / "thresholds.json")
    builder = joblib.load(output_dir / "feature_builder.joblib")
    preprocessing = _preprocessing(builder)
    background = pd.read_parquet(output_dir / "shap_background.parquet")
    schema = [{"name": name, "dtype": str(dtype)} for name, dtype in background.dtypes.items()]
    metadata = {
        "bundle_version": 1,
        "feature_set_id": _digest(schema),
        "preprocessing_id": _digest(preprocessing),
        "metrics": {key: value if math.isfinite(value) else None for key, value in run.data.metrics.items()},
        "thresholds": _read(output_dir / "thresholds.json"),
        "provenance": {
            "run_id": run_id,
            "experiment_id": run.info.experiment_id,
            "training_params": dict(run.data.params),
            "config": params,
            "data_fingerprint": (output_dir / "preparation_fingerprint.txt").read_text(),
            "tags": dict(run.data.tags),
        },
    }
    for name, value in (("schema.json", schema), ("preprocessing.json", preprocessing), ("metadata.json", metadata)):
        (output_dir / name).write_text(_json(value))
    manifest = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in REQUIRED}
    (output_dir / "manifest.json").write_text(_json(manifest))
    validate_bundle(output_dir)
    client.log_artifacts(run_id, str(output_dir), "bundle")
    return output_dir
