"""Verify a DVC-restored bundle against the configured MLflow registry."""
import argparse
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.config import ROOT, load_params
from src.models.bundle import validate_bundle
from src.storage import sqlite_initialization_lock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--bundle', type=Path)
    args = parser.parse_args(argv)
    metadata = validate_bundle(args.bundle or ROOT / 'artifacts' / f'{args.model}_model' / 'bundle')
    run_id = metadata['provenance']['run_id']
    try:
        tracking_uri = load_params()['mlflow']['tracking_uri']
        with sqlite_initialization_lock(tracking_uri):
            client = MlflowClient(tracking_uri=tracking_uri)
        run = client.get_run(run_id)
        versions = client.search_model_versions(f"name = 'credit_scoring_{args.model}'")
        if run.info.status != 'FINISHED' or not any(version.run_id == run_id for version in versions):
            raise ValueError('Run is not finished or has no matching registered model version')
    except Exception as error:
        raise RuntimeError(
            f'Bundle run {run_id} is not registered in the target MLflow; '
            f'retrain with `dvc repro fit@{args.model} --force`: {error}'
        ) from error
    print(f'Validated MLflow registration for {args.model}: {run_id}')


if __name__ == '__main__':
    main()
