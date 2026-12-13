"""Promotion gate: move the `champion` alias to the `challenger` version if it passes the checks."""
import argparse
import hashlib
import json
import logging
import math
import sys
import tempfile
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from src.config import load_params
from src.evaluation.fairness import FAIRNESS_ATTRIBUTES
from src.models.train import CHALLENGER_ALIAS, MODEL_REGISTRY

logger = logging.getLogger(__name__)

CHAMPION_ALIAS = "champion"
AUC_METRIC = "holdout_roc_auc"
DI_METRIC = "holdout_fairness_min_di"
FAIRNESS_METRICS = tuple(
    f"holdout_fairness_{attribute}_{metric}"
    for attribute in FAIRNESS_ATTRIBUTES
    for metric in ("di_ratio", "eo_gap")
)
APPROVAL_TAG = "release_approval"
APPROVAL_POLICY = "age_and_gender_v1"


# MLflow 3.x signals a missing alias with INVALID_PARAMETER_VALUE and a missing model with
# RESOURCE_DOES_NOT_EXIST; any other registry error must propagate rather than look like "no champion".
_NOT_FOUND_CODES = {INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST}


def _alias_version(client: MlflowClient, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException as e:
        if e.error_code in {ErrorCode.Name(c) for c in _NOT_FOUND_CODES}:
            return None
        raise


def _finite_metric(metrics: dict[str, float], metric: str, role: str, version: str) -> float | None:
    """Warn and return None when a metric is missing or non-finite."""
    value = metrics.get(metric)
    if value is None or not math.isfinite(value):
        logger.warning(f"Not promoting: {role} v{version} has missing or non-finite {metric} ({value})")
        return None
    return value


def promote(registered_name: str, params: dict, client: MlflowClient | None = None) -> bool:
    """Set alias `champion` on the `challenger` version when it passes the fairness and AUC gates.

    Fails closed: missing or non-finite metrics on the challenger (or a non-finite champion AUC)
    reject the promotion. Returns True when the challenger is (or already was) the champion.
    """
    client = client or MlflowClient(params["mlflow"]["tracking_uri"])
    challenger = _alias_version(client, registered_name, CHALLENGER_ALIAS)
    if challenger is None:
        logger.warning(f"Not promoting: {registered_name} has no '{CHALLENGER_ALIAS}' alias")
        return False
    champion = _alias_version(client, registered_name, CHAMPION_ALIAS)
    metrics = client.get_run(challenger.run_id).data.metrics
    auc = _finite_metric(metrics, AUC_METRIC, CHALLENGER_ALIAS, challenger.version)
    min_di = _finite_metric(metrics, DI_METRIC, CHALLENGER_ALIAS, challenger.version)
    if auc is None or min_di is None:
        return False

    fairness = {
        metric: _finite_metric(metrics, metric, CHALLENGER_ALIAS, challenger.version)
        for metric in FAIRNESS_METRICS
    }
    if any(value is None for value in fairness.values()):
        return False
    attribute_min_di = min(metrics[f"holdout_fairness_{attr}_di_ratio"] for attr in FAIRNESS_ATTRIBUTES)
    if min_di != attribute_min_di:
        logger.warning("Not promoting: %s disagrees with attribute metrics", DI_METRIC)
        return False

    di_min = params["fairness"]["di_min"]
    if min_di < di_min:
        logger.warning(f"Not promoting: {DI_METRIC}={min_di:.3f} is below fairness.di_min={di_min}")
        return False

    if champion is not None:
        champion_metrics = client.get_run(champion.run_id).data.metrics
        champion_auc = _finite_metric(champion_metrics, AUC_METRIC, CHAMPION_ALIAS, champion.version)
        if champion_auc is None:
            return False
        epsilon = params["gate"]["auc_epsilon"]
        if auc < champion_auc - epsilon:
            logger.warning(
                f"Not promoting: challenger AUC {auc:.4f} is worse than champion AUC "
                f"{champion_auc:.4f} by more than gate.auc_epsilon={epsilon}"
            )
            return False

    # Validate the exact run associated with the candidate registry version.
    from src.models.bundle import validate_bundle
    try:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = client.download_artifacts(challenger.run_id, "bundle", temporary)
            metadata = validate_bundle(Path(bundle))
            if metadata["provenance"]["run_id"] != challenger.run_id:
                raise ValueError("Bundle belongs to a different run")
            for metric, value in {AUC_METRIC: auc, DI_METRIC: min_di, **fairness}.items():
                if metadata["metrics"].get(metric) != value:
                    raise ValueError(f"Bundle metric mismatch: {metric}")
            bundle_digest = hashlib.sha256((Path(bundle) / "manifest.json").read_bytes()).hexdigest()
            approval = json.dumps(
                {"run_id": challenger.run_id, "bundle_checksum": bundle_digest, "policy": APPROVAL_POLICY},
                sort_keys=True,
            )
    except Exception as exc:
        logger.warning("Not promoting: invalid inference bundle: %s", exc)
        return False

    client.set_model_version_tag(registered_name, challenger.version, APPROVAL_TAG, approval)
    client.set_registered_model_alias(registered_name, CHAMPION_ALIAS, challenger.version)
    logger.info(
        f"Promoted {registered_name} v{challenger.version} to '{CHAMPION_ALIAS}' (AUC={auc:.4f}, min DI={min_di:.3f})"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote the challenger model to champion if it passes the gate")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_REGISTRY.keys(), help="Model name")
    parser.add_argument("--base", action="store_true", help="Use the base-feature-set registered model")
    parser.add_argument("--params", type=Path, default=None, help="Path to params.yaml")
    args = parser.parse_args()

    registered_name = f"credit_scoring_{args.model}{'_base' if args.base else ''}"
    if not promote(registered_name, load_params(args.params)):
        sys.exit(1)


if __name__ == "__main__":
    main()
