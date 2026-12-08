"""One selected, dtype-checked feature row shared by probability and SHAP."""

import time

import numpy as np
import pandas as pd
from fastapi import HTTPException
from scipy.special import expit
from src.features import scenarios


class Predictor:
    def __init__(self, release):
        self.release = release

    def predict(self, request):
        started = time.perf_counter()
        view = self.release.models.get(
            (request.model.registered_name, request.model.version)
        )
        if view is None:
            raise HTTPException(503, "Requested model version is unavailable")
        if request.snapshot_id != view.entry.snapshot_id:
            raise HTTPException(409, "Snapshot is incompatible with requested model")
        application = view.application.loc[
            view.application.SK_ID_CURR == request.client_id
        ].copy()
        if application.empty:
            raise HTTPException(404, "Client does not exist in snapshot")
        bundle = view.bundle
        try:
            self.scenario = scenarios.apply_overrides(application, request.overrides, bundle.builder)
            features = bundle.builder.transform_application(self.scenario, view.history.copy())
            names = [column["name"] for column in bundle.schema]
            features = features[names].copy()
            for column in bundle.schema:
                name, dtype = column["name"], column["dtype"]
                # An explicit null (or fractional scenario value) can widen a
                # trained integer column. Keep its numeric values/NaN intact;
                # casting back would reject missing cells or truncate values.
                if pd.api.types.is_integer_dtype(dtype) and pd.api.types.is_float_dtype(
                    features[name].dtype
                ):
                    features[name] = features[name].astype("float64")
                else:
                    features[name] = features[name].astype(dtype)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, f"Invalid scenario: {exc}") from exc
        explanation = None
        with bundle.lock:
            probability = float(bundle.wrapper.predict_proba(features.copy())[0])
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError("Invalid model probability")
            if request.explain:
                result = bundle.explainer.local_explanation(features.iloc[0].copy())
                contributions = np.asarray(result.values, dtype=float).reshape(-1)
                base = float(np.asarray(result.base_values).item())
                output_space = bundle.explainer.output_space
                total = base + contributions.sum()
                reconstructed = (
                    float(expit(total)) if output_space == "log_odds" else float(total)
                )
                if (
                    output_space not in {"log_odds", "probability"}
                    or not np.isfinite(contributions).all()
                ):
                    raise RuntimeError("Invalid SHAP explanation")
                if not np.isclose(reconstructed, probability, rtol=1e-6, atol=1e-6):
                    raise RuntimeError("SHAP additivity does not match prediction")
                values = np.asarray(result.data, dtype=float).reshape(-1)
                explanation = {
                    "base_value": base,
                    "output_space": output_space,
                    "feature_names": list(result.feature_names),
                    "values": [float(v) if np.isfinite(v) else None for v in values],
                    "contributions": contributions.tolist(),
                }
        threshold = bundle.metadata["thresholds"]["best_business_threshold"]
        return {
            "probability": probability,
            "threshold": threshold,
            "risk_label": "Low" if probability < threshold else "High",
            "model": request.model.model_dump(),
            "run_id": view.entry.run_id,
            "snapshot_id": view.entry.snapshot_id,
            "feature_set_id": bundle.metadata["feature_set_id"],
            "preprocessing_id": bundle.metadata["preprocessing_id"],
            "latency_ms": (time.perf_counter() - started) * 1000,
            "overrides": request.overrides,
            "explanation": explanation,
        }
