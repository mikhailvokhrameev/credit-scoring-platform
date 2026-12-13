"""Request orchestration; feature schemas and transformations live in serving."""

from rest_framework.exceptions import ValidationError

from .serving_client import ServingError


def score(client, data, refs):
    client_id = data["sk_id_curr"]
    catalog = client.catalog()
    overrides = dict(data.get("overrides", {}))
    categories = data.get("categorical_overrides", {})
    if set(overrides) & set(categories):
        raise ValidationError("Duplicate overrides are ambiguous")
    overrides.update(categories)
    for old, field in [("amt_income", "AMT_INCOME_TOTAL"), ("amt_credit", "AMT_CREDIT")]:
        if old in data:
            if field in overrides:
                raise ValidationError("Duplicate monetary override")
            overrides[field] = data[old]
    entries = []
    for ref in refs:
        ref = ref if ref is not None else catalog["default"]
        entry = next((m for m in catalog["models"] if m["model"] == ref), None)
        if entry is None:
            raise ServingError("Selected exact model version is unavailable")
        entries.append(entry)
    snapshot_id = data.get("snapshot_id", entries[0]["snapshot_id"])
    if any(entry["snapshot_id"] != snapshot_id for entry in entries):
        raise ValidationError({"snapshot_id": "Selected models must use the same compatible snapshot."})
    results = []
    for entry in entries:
        ref = entry["model"]
        payload = {
            "client_id": client_id,
            "model": ref,
            "snapshot_id": snapshot_id,
            "overrides": overrides,
            "explain": data["explain"],
        }
        result = client.predict(payload)
        baseline = client.predict({**payload, "overrides": {}}) if overrides else dict(result)
        required = {
            "model",
            "run_id",
            "snapshot_id",
            "feature_set_id",
            "preprocessing_id",
            "probability",
            "threshold",
            "risk_label",
            "overrides",
            "latency_ms",
            "explanation",
        }
        if (
            not required <= result.keys()
            or not required <= baseline.keys()
            or any(baseline[key] != result[key] for key in ("model", "run_id", "snapshot_id", "feature_set_id", "preprocessing_id", "threshold"))
            or result["model"] != ref
            or result["snapshot_id"] != payload["snapshot_id"]
            or any(result[key] != entry[key] for key in ("run_id", "feature_set_id", "preprocessing_id"))
        ):
            raise ServingError("Scoring service returned incompatible provenance")
        result["baseline"] = baseline
        result["canonical_threshold"] = result["threshold"]
        result["experimental_threshold"] = data.get("threshold")
        if "threshold" in data:
            result["threshold"] = data["threshold"]
            result["risk_label"] = "Low" if result["probability"] < result["threshold"] else "High"
        results.append(result)
    return client_id, results
