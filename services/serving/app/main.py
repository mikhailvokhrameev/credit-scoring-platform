"""Internal scoring API. Operators activate trusted files; HTTP has no model management."""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .predictor import Predictor
from .registry import Registry
from .schemas import (
    CatalogResponse,
    ClientResponse,
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    PresetsResponse,
    SearchResponse,
)

logger = logging.getLogger("uvicorn.error.inference")
logger.setLevel(logging.INFO)


def clean(frame):
    # pandas' own JSON encoder preserves explicit missing cells as JSON null.
    import json

    return json.loads(frame.to_json(orient="records"))


def create_app(registry=None, manifest_path=None, poll_seconds=None):
    registry = registry if registry is not None else Registry()
    manifest_path = manifest_path or os.getenv("SERVING_RELEASE_MANIFEST")
    poll_seconds = float(poll_seconds or os.getenv("SERVING_RELOAD_SECONDS", "1"))
    if poll_seconds <= 0:
        raise ValueError("Release polling interval must be positive")

    async def reload_release():
        try:
            await asyncio.to_thread(registry.reload, manifest_path)
        except Exception:
            logger.exception(
                "Release preparation failed; retaining last validated release"
            )

    async def watch():
        while True:
            await asyncio.sleep(poll_seconds)
            await reload_release()

    @asynccontextmanager
    async def lifespan(app):
        watcher = None
        if manifest_path:
            await reload_release()
            watcher = asyncio.create_task(watch())
        yield
        if watcher is not None:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    api = FastAPI(
        title="Credit scoring serving",
        version="1.0.0",
        lifespan=lifespan,
        responses={422: {"model": ErrorResponse}},
    )
    api.state.registry = registry

    @api.middleware("http")
    async def prediction_context(request, call_next):
        if request.url.path != "/v1/predictions":
            return await call_next(request)
        request.state.inference_id = uuid.uuid4().hex
        request.state.inference_started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.inference_id
        return response

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        if request.url.path == "/v1/predictions":
            body = exc.body if isinstance(exc.body, dict) else {}
            model = body.get("model") if isinstance(body.get("model"), dict) else {}
            def safe(value, pattern):
                return value if isinstance(value, str) and re.fullmatch(pattern, value) else None
            logger.info(json.dumps({
                "event": "inference", "request_id": request.state.inference_id,
                "release_id": None,
                "registered_name": safe(model.get("registered_name"), r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}"),
                "model_version": safe(model.get("version"), r"[1-9][0-9]{0,29}"),
                "snapshot_id": safe(body.get("snapshot_id"), r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}"),
                "latency_ms": (time.perf_counter() - request.state.inference_started) * 1000,
                "error_type": "HTTP_422",
            }))
        # Never echo non-finite input values into JSONResponse: that would turn
        # validation failures into JSON serialization errors (500).
        detail = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()[:10]
        )
        return JSONResponse(status_code=422, content={"detail": detail})

    def active():
        release = registry.active
        if release is None:
            raise HTTPException(503, "No validated release is ready")
        return release

    unavailable = {503: {"model": ErrorResponse}}

    @api.get(
        "/health/live", response_model=HealthResponse, response_model_exclude_none=True
    )
    def live():
        return {"status": "live"}

    @api.get("/health/ready", response_model=HealthResponse, responses=unavailable)
    def ready():
        return {"status": "ready", "release_id": active().release_id}

    @api.get("/v1/models", response_model=CatalogResponse, responses=unavailable)
    def models():
        release = active()
        return {
            "release_id": release.release_id,
            "default": release.default.model_dump(),
            "models": [
                {
                    "model": {
                        "registered_name": view.entry.registered_name,
                        "version": view.entry.version,
                    },
                    "algorithm": type(view.bundle.wrapper).__name__,
                    "status_at_release": "included",
                    "trained_at": view.entry.trained_at or view.bundle.metadata["provenance"].get("trained_at"),
                    "run_id": view.entry.run_id,
                    "snapshot_id": view.entry.snapshot_id,
                    "feature_set_id": view.bundle.metadata["feature_set_id"],
                    "preprocessing_id": view.bundle.metadata["preprocessing_id"],
                    "data_version": view.bundle.metadata["provenance"][
                        "data_fingerprint"
                    ],
                    "metrics": view.bundle.metadata["metrics"],
                    "thresholds": view.bundle.metadata["thresholds"],
                }
                for view in release.models.values()
            ],
        }

    def client_view(release, snapshot_id, registered_name=None, version=None):
        if registered_name is not None or version is not None:
            if registered_name is None or version is None:
                raise HTTPException(422, "Both registered_name and version are required")
            view = release.models.get((registered_name, version))
            if view is None:
                raise HTTPException(404, "Exact model version is unavailable")
            if snapshot_id is not None and view.entry.snapshot_id != snapshot_id:
                raise HTTPException(409, "Model and snapshot are incompatible")
            return view
        if snapshot_id is None:
            return release.models[
                (release.default.registered_name, release.default.version)
            ]
        view = next(
            (v for v in release.models.values() if v.entry.snapshot_id == snapshot_id),
            None,
        )
        if view is None:
            raise HTTPException(409, "Snapshot is unavailable")
        return view

    @api.get(
        "/v1/clients/presets",
        response_model=PresetsResponse,
        responses={**unavailable, 409: {"model": ErrorResponse}},
    )
    def presets(snapshot_id: str | None = None):
        view = client_view(active(), snapshot_id)
        return {"snapshot_id": view.entry.snapshot_id, "presets": view.presets}

    @api.get(
        "/v1/clients/search",
        response_model=SearchResponse,
        responses={**unavailable, 409: {"model": ErrorResponse}},
    )
    def search(
        q: str = "",
        snapshot_id: str | None = None,
        limit: int = Query(20, ge=1, le=100),
    ):
        view = client_view(active(), snapshot_id)
        ids = view.application.SK_ID_CURR
        ids = ids[ids.astype(str).str.contains(q, regex=False)].head(limit)
        return {
            "snapshot_id": view.entry.snapshot_id,
            "clients": [{"client_id": int(i)} for i in ids],
        }

    @api.get(
        "/v1/clients/{client_id}",
        response_model=ClientResponse,
        responses={
            **unavailable,
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
        },
    )
    def client(
        client_id: int,
        snapshot_id: str | None = None,
        registered_name: str | None = Query(None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=200),
        version: str | None = Query(None, pattern=r"^[1-9][0-9]*$", max_length=30),
    ):
        view = client_view(active(), snapshot_id, registered_name, version)
        frame = view.application.loc[view.application.SK_ID_CURR == client_id]
        if frame.empty:
            raise HTTPException(404, "Client does not exist in snapshot")
        from src.features.application import build_application_features
        from src.features.scenarios import CATEGORY_FIELDS, NUMERIC_FIELDS

        builder = view.bundle.builder
        application = frame[builder.application_columns]
        prepared = builder.app_preprocessor.transform_categorical(
            builder.app_preprocessor.fix_anomalies(application)
        )
        engineered = build_application_features(prepared)
        derived_columns = sorted((set(engineered.columns) - set(application.columns)) & set(builder.output_columns))

        return {
            "client_id": client_id,
            "model": {"registered_name": view.entry.registered_name, "version": view.entry.version},
            "snapshot_id": view.entry.snapshot_id,
            "application": clean(frame)[0],
            "money_unit": "Home Credit units",
            "override_fields": sorted((NUMERIC_FIELDS | CATEGORY_FIELDS) & set(frame)),
            "categorical_options": {
                key: sorted(view.bundle.builder.app_preprocessor.category_mappings.get(key, {}))
                for key in sorted(CATEGORY_FIELDS & set(frame))
            },
            "numeric_ranges": {
                key: {"min": None, "max": 0 if key.startswith("DAYS_") else None}
                for key in sorted(NUMERIC_FIELDS & set(frame))
            },
            "derived_features": clean(engineered[derived_columns])[0] if derived_columns else {},
            "missing_policy": "Absent overrides preserve values; explicit null sets missing",
            "days_unit": "nonpositive raw days; UI years must be converted before submission",
        }

    @api.post(
        "/v1/predictions",
        response_model=PredictionResponse,
        responses={code: {"model": ErrorResponse} for code in (404, 409, 503)},
    )
    def predictions(request: PredictionRequest, http_request: Request):
        request_id = http_request.state.inference_id
        started = http_request.state.inference_started
        release = None
        error_type = None
        try:
            # Capture precisely once before any work.
            release = active()
            predictor = Predictor(release)
            result = predictor.predict(request)
            validated = PredictionResponse.model_validate(result)
            from .monitoring import record_prediction

            try:
                record_prediction(release.release_id, predictor.scenario, result, request_id)
            except Exception:  # noqa: BLE001 - monitoring must not interrupt scoring
                logger.warning("Unable to collect inference observation")
            return validated
        except HTTPException as exc:
            error_type = f"HTTP_{exc.status_code}"
            raise
        except Exception as exc:  # noqa: BLE001 - return a sanitized error and retain correlation
            error_type = type(exc).__name__
            return JSONResponse(status_code=500, content={"detail": "Inference failed"})
        finally:
            logger.info(json.dumps({
                "event": "inference", "request_id": request_id,
                "release_id": release.release_id if release else None,
                "registered_name": request.model.registered_name,
                "model_version": request.model.version, "snapshot_id": request.snapshot_id,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "error_type": error_type,
            }))

    return api


app = create_app()
