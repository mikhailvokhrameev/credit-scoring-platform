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
        return self._request("GET", "/v1/models")

    def presets(self, params):
        return self._request("GET", "/v1/clients/presets", params=params)

    def search(self, params):
        return self._request("GET", "/v1/clients/search", params=params)

    def client(self, client_id, params):
        return self._request("GET", f"/v1/clients/{client_id}", params=params)

    def predict(self, payload):
        return self._request("POST", "/v1/predictions", json=payload)
