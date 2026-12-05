"""Deterministic unlabeled Kaggle-test snapshots paired with a validated bundle."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import ROOT, load_params
from src.models.bundle import validate_bundle


def export_demo_snapshot(
    bundle_dir: Path, tables: dict[str, pd.DataFrame], output_dir: Path, *, demo_config: dict | None = None
) -> Path:
    metadata = validate_bundle(bundle_dir)
    builder = joblib.load(Path(bundle_dir) / "feature_builder.joblib")
    config = load_params()["demo"] if demo_config is None else demo_config
    application = tables["application_test"].copy()
    if "TARGET" in application:
        raise ValueError("TARGET must not occur in Kaggle application_test")
    if application.SK_ID_CURR.duplicated().any():
        raise ValueError("Duplicate demonstration client IDs")
    # Reject accidental train/holdout substitution even if labels were removed.
    if "application_train" in tables and set(application.SK_ID_CURR) & set(tables["application_train"].SK_ID_CURR):
        raise ValueError("Demonstration IDs overlap labeled training/holdout IDs")
    holdout_path = ROOT / config["holdout_ids"]
    holdout_ids = json.loads(holdout_path.read_text())
    if set(application.SK_ID_CURR) & set(holdout_ids):
        raise ValueError("Demonstration IDs overlap holdout IDs")
    application = application.sort_values("SK_ID_CURR").head(config["max_clients"]).reset_index(drop=True)
    if application.empty:
        raise ValueError("No Kaggle-test demonstration clients")
    history = builder.history_features(tables)
    if "SK_ID_CURR" not in history.columns and history.index.name == "SK_ID_CURR":
        history = history.reset_index()
    history = (
        history.loc[history.SK_ID_CURR.isin(application.SK_ID_CURR)].sort_values("SK_ID_CURR").reset_index(drop=True)
    )
    schema = json.loads((Path(bundle_dir) / "schema.json").read_text())
    features = builder.transform_application(application, history)
    features = features[[item["name"] for item in schema]].astype({item["name"]: item["dtype"] for item in schema})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {"application.parquet": application, "history.parquet": history, "features.parquet": features}
    for name, frame in payloads.items():
        frame.to_parquet(output_dir / name)
    # Fixed filters, ordered by client id; thresholds are configuration, never inferred from labels.
    presets = {
        "first": int(application.SK_ID_CURR.iloc[0]),
        "credit_above_income": application.loc[application.AMT_CREDIT > application.AMT_INCOME_TOTAL, "SK_ID_CURR"]
        .astype(int)
        .tolist(),
        "missing_external_score": application.loc[
            application[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].isna().any(axis=1), "SK_ID_CURR"
        ]
        .astype(int)
        .tolist(),
    }
    manifest = {
        "snapshot_version": 1,
        "source": "application_test",
        "money_unit": "Home Credit units",
        "feature_set_id": metadata["feature_set_id"],
        "preprocessing_id": metadata["preprocessing_id"],
        "run_id": metadata["provenance"]["run_id"],
        "presets": presets,
        "schema": schema,
        "missing_policy": "non-finite numeric values become NaN; model uses bundled fitted policy",
        "checksums": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in payloads},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return output_dir


def main():
    from src.data.loader import DataLoader

    config = load_params()["demo"]
    tables = DataLoader(raw_dir=str(ROOT / config["raw_dir"]), cache_dir=str(ROOT / config["cache_dir"])).load_all()
    export_demo_snapshot(ROOT / config["bundle_dir"], tables, ROOT / config["output_dir"], demo_config=config)


if __name__ == "__main__":
    main()
