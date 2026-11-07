"""Versioned internal HTTP contract. Artifact locations never enter HTTP requests."""

import math
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
)
from src.features.scenarios import CATEGORY_FIELDS, NUMERIC_FIELDS


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(ClosedModel):
    registered_name: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=200
    )
    version: str = Field(pattern=r"^[1-9][0-9]*$", max_length=30)


class PredictionRequest(ClosedModel):
    client_id: StrictInt
    model: ModelRef
    snapshot_id: StrictStr = Field(min_length=1, max_length=200)
    overrides: dict[str, Any] = Field(default_factory=dict)
    explain: StrictBool = False

    @field_validator("overrides")
    @classmethod
    def validate_overrides(cls, values):
        for key, value in values.items():
            if key not in NUMERIC_FIELDS | CATEGORY_FIELDS:
                raise ValueError(f"Unknown override field: {key}")
            if value is None:
                continue
            if key in NUMERIC_FIELDS:
                try:
                    valid = (
                        not isinstance(value, bool)
                        and isinstance(value, (int, float))
                        and math.isfinite(value)
                    )
                except OverflowError:
                    valid = False
                if not valid:
                    raise ValueError(f"Invalid numeric override: {key}")
                if key.startswith("DAYS_") and value > 0:
                    raise ValueError(f"{key} requires nonpositive raw days")
            elif not isinstance(value, str):
                raise ValueError(f"Invalid category override: {key}")
        return values


class Explanation(ClosedModel):
    base_value: float
    output_space: str = Field(pattern=r"^(log_odds|probability)$")
    feature_names: list[str]
    values: list[float | None]
    contributions: list[float]


class PredictionResponse(ClosedModel):
    probability: float
    threshold: float
    risk_label: str = Field(pattern=r"^(Low|High)$")
    model: ModelRef
    run_id: str
    snapshot_id: str
    feature_set_id: str
    preprocessing_id: str
    latency_ms: float
    overrides: dict[str, Any]
    explanation: Explanation | None


class ErrorResponse(ClosedModel):
    detail: str


class HealthResponse(ClosedModel):
    status: str
    release_id: str | None = None


class CatalogModel(ClosedModel):
    algorithm: str
    status_at_release: str
    trained_at: str | None
    model: ModelRef
    run_id: str
    snapshot_id: str
    feature_set_id: str
    preprocessing_id: str
    data_version: str
    metrics: dict[str, float | None]
    thresholds: dict[str, float]


class CatalogResponse(ClosedModel):
    release_id: str
    default: ModelRef
    models: list[CatalogModel]


class PresetsResponse(ClosedModel):
    snapshot_id: str
    presets: dict[str, Any]


class ClientSummary(ClosedModel):
    client_id: int


class SearchResponse(ClosedModel):
    snapshot_id: str
    clients: list[ClientSummary]


class ClientResponse(ClientSummary):
    model: ModelRef
    snapshot_id: str
    application: dict[str, Any]
    money_unit: str
    override_fields: list[str]
    categorical_options: dict[str, list[str]]
    missing_policy: str
    days_unit: str
