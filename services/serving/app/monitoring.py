"""Opt-in append-only inference observations, separate from diagnostic logs."""

import json
import logging
import math
import os
from datetime import datetime, timezone

from src.features.scenarios import NUMERIC_FIELDS

logger = logging.getLogger(__name__)


def record_prediction(release, request, result, request_id):
    path = os.getenv("INFERENCE_OBSERVATIONS_PATH")
    if not path:
        return
    allowed = set(filter(None, os.getenv("INFERENCE_MONITOR_FEATURES", "").split(",")))
    allowed &= NUMERIC_FIELDS
    view = release.models[(request.model.registered_name, request.model.version)]
    row = view.application.loc[view.application.SK_ID_CURR == request.client_id].iloc[0]
    features = {}
    for name in sorted(allowed & set(row.index)):
        value = request.overrides.get(name, row[name])
        if value is None:
            features[name] = None
        else:
            try:
                value = float(value)
                features[name] = value if math.isfinite(value) else None
            except (TypeError, ValueError):
                continue
    observation = {"timestamp": datetime.now(timezone.utc).isoformat(), "request_id": request_id,
                   "release_id": release.release_id, "model": result["model"],
                   "snapshot_id": result["snapshot_id"], "probability": result["probability"], "features": features}
    try:
        data = (json.dumps(observation, allow_nan=False) + "\n").encode()
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
    except OSError:
        logger.warning("Unable to write inference observation")
