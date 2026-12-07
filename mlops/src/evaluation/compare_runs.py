"""Report evaluation metrics and comparability for explicitly selected MLflow runs."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import load_params
from src.models.run_metadata import CANDIDATE_EVALUATION_PROTOCOL, THRESHOLDS_ARTIFACT, TRAINING_CONFIG_ARTIFACT

_CONDITIONS = (
    "data_version", "split_sha256", "oof_folds_sha256", "holdout_data_sha256",
    "oof_protocol_id", "fn_cost", "fp_cost",
)


def _json_artifact(client, run_id, path):
    directory = path.rsplit("/", 1)[0]
    if any(entry.path == path for entry in client.list_artifacts(run_id, directory)):
        with TemporaryDirectory() as destination:
            local_path = client.download_artifacts(run_id, path, destination)
            return json.loads(Path(local_path).read_text(encoding="utf-8"))
    return None


def _finite(value):
    return value if math.isfinite(value) else None


def _cost(params, name):
    try:
        return _finite(float(params[name]))
    except (KeyError, ValueError):
        return None


def _run_report(client, run_id):
    run = client.get_run(run_id)
    metrics, params, tags = run.data.metrics, run.data.params, run.data.tags
    config = _json_artifact(client, run_id, TRAINING_CONFIG_ARTIFACT)
    experiment = (config or {}).get("experiment", {})
    conditions = {name: tags.get(name) for name in _CONDITIONS}
    for name in ("data_version", "split_sha256"):
        conditions[name] = conditions[name] or experiment.get(name)
    for name in ("fn_cost", "fp_cost"):
        conditions[name] = _cost(params, name)

    def evaluation(prefix):
        values = {key[len(prefix):]: _finite(value) for key, value in metrics.items()
                  if key.startswith(prefix)}
        return values or None

    holdout = evaluation("holdout_")
    protocol = tags.get("evaluation_protocol")
    if protocol is None and holdout is not None:
        protocol = CANDIDATE_EVALUATION_PROTOCOL
    return {
        "run_id": run_id,
        "run_name": run.info.run_name,
        "model": tags.get("training_model") or experiment.get("model"),
        "status": run.info.status,
        "training_config": config,
        "logged_params": params,
        "thresholds": _json_artifact(client, run_id, THRESHOLDS_ARTIFACT),
        "evaluation_protocol": protocol,
        "conditions": conditions,
        "oof": evaluation("final_oof_"),
        "holdout": holdout,
        "legacy_cv_metrics": {key: _finite(value) for key, value in metrics.items() if key.startswith("cv_")},
    }


def compare_runs(client: MlflowClient, run_ids: list[str]) -> dict:
    runs = [_run_report(client, run_id) for run_id in dict.fromkeys(run_ids)]
    groups = defaultdict(list)
    for run in runs:
        conditions = run["conditions"]
        loss = (run["oof"] or {}).get("business_loss")
        basis = tuple(conditions[key] for key in ("oof_protocol_id", "fn_cost", "fp_cost"))
        if run["status"] != "FINISHED":
            run["oof_ranking_status"] = "run_not_finished"
        elif loss is None:
            run["oof_ranking_status"] = "business_loss_unavailable"
        elif not basis[0] or None in basis:
            run["oof_ranking_status"] = "protocol_or_costs_unavailable"
        else:
            groups[basis].append(run)

    rankings = []
    for group in groups.values():
        for run in group:
            run["oof_ranking_status"] = "ranked" if len(group) > 1 else "no_comparable_run"
        if len(group) > 1:
            ordered = sorted(group, key=lambda run: run["oof"]["business_loss"])
            rankings.append([run["run_id"] for run in ordered])

    return {
        "runs": runs,
        "different_conditions": [
            key for key in _CONDITIONS
            if len({run["conditions"][key] for run in runs if run["conditions"][key] is not None}) > 1
        ],
        "oof_business_loss_rankings": rankings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", metavar="RUN_ID", nargs="+")
    parser.add_argument("--tracking-uri", help="Defaults to MLFLOW_TRACKING_URI or params.yaml")
    parser.add_argument("--output", type=Path, help="Write the JSON report to a file")
    args = parser.parse_args(argv)
    uri = args.tracking_uri or load_params()["mlflow"]["tracking_uri"]
    try:
        report = compare_runs(MlflowClient(tracking_uri=uri), args.run_ids)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        else:
            json.dump(report, sys.stdout, indent=2, allow_nan=False)
            print()
    except (MlflowException, OSError, ValueError) as exc:
        parser.exit(1, f"Could not generate comparison: {exc}\n")


if __name__ == "__main__":
    main()
