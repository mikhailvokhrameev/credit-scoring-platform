"""Trusted local release reader with prepare-then-swap activation.

Only the operator supplied manifest path is read. Paths inside it are relative to
its directory and confined there, including symlinks. Hashes bind all payloads
before joblib deserialization; this is integrity checking, not authentication.
"""

import hashlib
import json
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import joblib
import pandas as pd
from pydantic import Field
from src.evaluation.explainer import ModelExplainer
from src.features.scenarios import build_scenario_features
from src.models.bundle import REQUIRED, validate_bundle

from .schemas import ClosedModel, ModelRef


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def confined(root, relative):
    value = Path(relative)
    if value.is_absolute() or ":" in str(value) or ".." in value.parts:
        raise ValueError("Artifact path must be a confined relative path")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes trusted release directory")
    return path


def verified(root, relative, expected):
    path = confined(root, relative)
    if checksum(path) != expected:
        raise ValueError(f"Artifact checksum mismatch: {relative}")
    return path


class ReleaseEntry(ModelRef):
    run_id: str = Field(min_length=1)
    bundle: str
    bundle_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    snapshot: str
    snapshot_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    snapshot_id: str = Field(min_length=1)


class ReleaseManifest(ClosedModel):
    release_version: int = Field(ge=1, le=1)
    release_id: str = Field(min_length=1)
    default: ModelRef
    models: list[ReleaseEntry] = Field(min_length=1)


@dataclass(frozen=True)
class Bundle:
    wrapper: object
    builder: object
    metadata: dict
    schema: list
    explainer: object
    temporary: object
    lock: object = field(default_factory=threading.RLock)


@dataclass(frozen=True)
class ModelView:
    entry: ReleaseEntry
    bundle: Bundle
    application: pd.DataFrame
    history: pd.DataFrame
    features: pd.DataFrame
    presets: dict


@dataclass(frozen=True)
class Release:
    release_id: str
    default: ModelRef
    models: Mapping

    def first(self):
        return next(iter(self.models.values()))


class Registry:
    def __init__(self):
        self.active = None
        self._cache = {}
        self._reload_lock = threading.Lock()
        self._manifest_digest = None
        self._manifest_path = None

    def reload(self, path):
        """Validate all entries, then publish one immutable reference assignment.

        Callers retain their captured Release throughout a request. A failed
        preparation leaves both the active release and the cache unchanged.
        """
        with self._reload_lock:
            path = Path(path).resolve()
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest == self._manifest_digest and path == self._manifest_path:
                return False
            manifest = ReleaseManifest.model_validate_json(content)
            views, cache = {}, dict(self._cache)
            for entry in manifest.models:
                key = (entry.registered_name, entry.version)
                if key in views:
                    raise ValueError("Duplicate model version in release")
                bundle_dir = confined(path.parent, entry.bundle)
                verified(bundle_dir, "manifest.json", entry.bundle_checksum)
                bundle_manifest = json.loads((bundle_dir / "manifest.json").read_text())
                for name in REQUIRED:
                    verified(bundle_dir, name, bundle_manifest[name])
                cache_key = (*key, entry.bundle_checksum)
                bundle = cache.get(cache_key)
                if bundle is None:
                    metadata = validate_bundle(bundle_dir)
                    wrapper = joblib.load(bundle_dir / "model.joblib")
                    builder = joblib.load(bundle_dir / "feature_builder.joblib")
                    schema = json.loads((bundle_dir / "schema.json").read_text())
                    background = pd.read_parquet(bundle_dir / "shap_background.parquet")
                    temporary = tempfile.TemporaryDirectory(prefix="serving-shap-")
                    config = metadata["provenance"]["config"]
                    explainer = ModelExplainer(
                        wrapper,
                        background,
                        seed=config["seed"],
                        max_background_samples=len(background),
                        output_dir=Path(temporary.name),
                    )
                    bundle = Bundle(
                        wrapper, builder, metadata, schema, explainer, temporary
                    )
                    cache[cache_key] = bundle
                if bundle.metadata["provenance"]["run_id"] != entry.run_id:
                    raise ValueError("Release run ID differs from bundle")
                snapshot_dir = confined(path.parent, entry.snapshot)
                verified(snapshot_dir, "manifest.json", entry.snapshot_checksum)
                snapshot = json.loads((snapshot_dir / "manifest.json").read_text())
                if (
                    snapshot.get("snapshot_version") != 1
                    or snapshot.get("source") != "application_test"
                ):
                    raise ValueError("Unsupported demonstration snapshot")
                for name in ("feature_set_id", "preprocessing_id"):
                    if snapshot.get(name) != bundle.metadata[name]:
                        raise ValueError(f"Snapshot {name} differs from bundle")
                if (
                    snapshot.get("run_id") != entry.run_id
                    or snapshot.get("schema") != bundle.schema
                ):
                    raise ValueError(
                        "Snapshot run or ordered schema differs from bundle"
                    )
                names = {"application.parquet", "history.parquet", "features.parquet"}
                if set(snapshot["checksums"]) != names:
                    raise ValueError("Incomplete snapshot checksums")
                frames = {
                    name: pd.read_parquet(
                        verified(snapshot_dir, name, snapshot["checksums"][name])
                    )
                    for name in names
                }
                application, history, features = (
                    frames[n]
                    for n in (
                        "application.parquet",
                        "history.parquet",
                        "features.parquet",
                    )
                )
                if (
                    "TARGET" in application
                    or "TARGET" in history
                    or "TARGET" in features
                ):
                    raise ValueError("TARGET forbidden in demonstration snapshot")
                if (
                    "SK_ID_CURR" not in application
                    or application.empty
                    or application.SK_ID_CURR.duplicated().any()
                ):
                    raise ValueError("Invalid snapshot client IDs")
                if not pd.api.types.is_integer_dtype(application.SK_ID_CURR):
                    raise ValueError("Snapshot client IDs must be integers")
                if "SK_ID_CURR" not in history or history.SK_ID_CURR.duplicated().any():
                    raise ValueError("Invalid history client IDs")
                if not set(history.SK_ID_CURR).issubset(set(application.SK_ID_CURR)):
                    raise ValueError("History outside snapshot cohort")
                expected = build_scenario_features(
                    application, {}, bundle.builder, history
                )
                schema_names = [column["name"] for column in bundle.schema]
                schema_types = {
                    column["name"]: column["dtype"] for column in bundle.schema
                }
                expected = expected[schema_names].astype(schema_types)
                try:
                    pd.testing.assert_frame_equal(expected, features)
                except AssertionError as exc:
                    raise ValueError(
                        "Snapshot feature schema/values differ from fitted runtime"
                    ) from exc
                views[key] = ModelView(
                    entry, bundle, application, history, features, snapshot["presets"]
                )
            default = (manifest.default.registered_name, manifest.default.version)
            if default not in views:
                raise ValueError("Default model absent from approved release")
            # One snapshot id denotes one raw/history cohort even with per-model feature views.
            cohorts = {}
            for view in views.values():
                signature = (
                    checksum(
                        confined(path.parent, view.entry.snapshot)
                        / "application.parquet"
                    ),
                    checksum(
                        confined(path.parent, view.entry.snapshot) / "history.parquet"
                    ),
                )
                previous = cohorts.setdefault(view.entry.snapshot_id, signature)
                if previous != signature:
                    raise ValueError(
                        "Shared snapshot ID refers to different source cohorts"
                    )
            candidate = Release(
                manifest.release_id, manifest.default, MappingProxyType(views)
            )
            self._cache = {
                (*key, view.entry.bundle_checksum): view.bundle
                for key, view in views.items()
            }
            self.active = candidate
            self._manifest_digest = digest
            self._manifest_path = path
            return True
