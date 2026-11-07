"""Bounded HTTP adapter to the internal versioned scoring service."""

import math

import httpx
from django.conf import settings
from rest_framework.exceptions import APIException


class ServingError(APIException):
    status_code = 503
    default_detail = "Scoring service is unavailable. Please retry later."


class ServingTimeout(ServingError):
    status_code = 504
    default_detail = "Scoring service timed out. Please retry later."


class ServingClient:
    def _request(self, method, path, **kwargs):
        try:
            connect = float(settings.SERVING_CONNECT_TIMEOUT)
            read = float(settings.SERVING_READ_TIMEOUT)
            if not all(math.isfinite(v) and v > 0 for v in (connect, read)):
                raise ValueError("Serving timeouts must be finite and positive")
            with httpx.Client(base_url=settings.SERVING_URL, timeout=httpx.Timeout(read, connect=connect)) as client:
                response = client.request(method, path, **kwargs)
            if response.status_code != 200:
                error = ServingError()
                error.status_code = response.status_code if response.status_code in (404, 409, 422, 503, 504) else 503
                raise error
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError("Serving response must be an object")
            return result
        except httpx.TimeoutException as exc:
            raise ServingTimeout() from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ServingError() from exc

    def catalog(self):
        catalog = self._request("GET", "/v1/models")
        models = catalog.get("models")
        if not (
            _model_ref(catalog.get("default"))
            and isinstance(models, list)
            and all(_identity(entry) for entry in models)
            and any(entry["model"] == catalog["default"] for entry in models)
            and len({(entry["model"]["registered_name"], entry["model"]["version"]) for entry in models}) == len(models)
        ):
            raise ServingError("Scoring service returned an invalid catalog")
        return catalog

    def presets(self, params):
        return self._request("GET", "/v1/clients/presets", params=params)

    def search(self, params):
        return self._request("GET", "/v1/clients/search", params=params)

    def client(self, client_id, params):
        return self._request("GET", f"/v1/clients/{client_id}", params=params)

    def predict(self, payload):
        result = self._request("POST", "/v1/predictions", json=payload)
        validate_prediction(result, payload)
        return result


def _number(value, minimum=None, maximum=None):
    try:
        return (
            type(value) in (int, float)
            and math.isfinite(value)
            and (minimum is None or value >= minimum)
            and (maximum is None or value <= maximum)
        )
    except OverflowError:
        return False


def _model_ref(value):
    import re

    return (
        isinstance(value, dict)
        and set(value) == {"registered_name", "version"}
        and isinstance(value["registered_name"], str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", value["registered_name"]) is not None
        and isinstance(value["version"], str)
        and re.fullmatch(r"[1-9][0-9]{0,29}", value["version"]) is not None
    )


def _identity(value):
    return (
        isinstance(value, dict)
        and _model_ref(value.get("model"))
        and all(
            isinstance(value.get(key), str) and bool(value[key])
            for key in ("snapshot_id", "run_id", "feature_set_id", "preprocessing_id")
        )
    )


def _explanation(value):
    if value is None:
        return True
    if not isinstance(value, dict) or not _number(value.get("base_value")):
        return False
    if value.get("output_space") not in ("probability", "log_odds"):
        return False
    names, values, contributions = (value.get(key) for key in ("feature_names", "values", "contributions"))
    return (
        all(isinstance(part, list) for part in (names, values, contributions))
        and len(names) == len(values) == len(contributions)
        and all(isinstance(name, str) for name in names)
        and all(item is None or _number(item) for item in values)
        and all(_number(item) for item in contributions)
    )


def validate_prediction(result, payload):
    overrides = result.get("overrides")
    expected = payload["overrides"]
    same_overrides = (
        isinstance(overrides, dict)
        and overrides.keys() == expected.keys()
        and all(
            (value is None and expected[key] is None)
            or (isinstance(value, str) and isinstance(expected[key], str) and value == expected[key])
            or (_number(value) and _number(expected[key]) and value == expected[key])
            for key, value in overrides.items()
        )
    )
    if not (
        _identity(result)
        and same_overrides
        and _number(result.get("probability"), 0, 1)
        and _number(result.get("threshold"), 0, 1)
        and _number(result.get("latency_ms"), 0)
        and result.get("risk_label") in ("Low", "High")
        and result["risk_label"] == ("Low" if result["probability"] < result["threshold"] else "High")
        and "explanation" in result
        and _explanation(result["explanation"])
        and (not payload["explain"] or result["explanation"] is not None)
    ):
        raise ServingError("Scoring service returned an invalid prediction or scenario")
