"""Trusted local release reader with prepare-then-swap activation.

Only the operator supplied manifest path is read. Paths inside it are relative to
its directory and confined there, including symlinks. Hashes bind all payloads
before joblib deserialization; this is integrity checking, not authentication.
"""

import hashlib
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import pandas as pd
from src.features.snapshot import validate_snapshot
from src.models.bundle import REQUIRED, validate_bundle
from src.models.release_manifest import ModelRef, ReleaseEntry, ReleaseManifest
from src.models.serving_bundle import prepare_serving_bundle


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
                    wrapper, builder, schema, explainer, temporary = prepare_serving_bundle(bundle_dir, metadata)
                    bundle = Bundle(
                        wrapper, builder, metadata, schema, explainer, temporary
                    )
                    cache[cache_key] = bundle
                if bundle.metadata["provenance"]["run_id"] != entry.run_id:
                    raise ValueError("Release run ID differs from bundle")
                snapshot_dir = confined(path.parent, entry.snapshot)
                verified(snapshot_dir, "manifest.json", entry.snapshot_checksum)
                snapshot, application, history, features = validate_snapshot(
                    snapshot_dir, bundle.metadata, bundle.schema, bundle.builder
                )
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
