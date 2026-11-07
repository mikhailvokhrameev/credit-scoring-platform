"""Export a complete validated inference bundle from a final MLflow run."""
import argparse
from pathlib import Path

from src.config import load_params
from src.models.bundle import export_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--params", type=Path)
    args = parser.parse_args()
    export_bundle(args.run_id, args.output_dir, load_params(args.params))


if __name__ == "__main__":
    main()
