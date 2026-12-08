"""Compare two time periods of explicitly collected inference observations."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.features.scenarios import NUMERIC_FIELDS
from src.monitoring.drift import psi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--split", required=True, help="ISO 8601 timestamp with timezone")
    parser.add_argument("--model", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--features", default="", help="Comma-separated numeric monitored features")
    args = parser.parse_args()
    split = datetime.fromisoformat(args.split)
    if split.tzinfo is None:
        parser.error("--split requires a timezone")
    features = list(filter(None, args.features.split(",")))
    if not set(features) <= NUMERIC_FIELDS:
        parser.error("Only supported numeric scenario features are allowed")
    periods = [[], []]
    with args.observations.open() as stream:
        for line in stream:
            record = json.loads(line)
            if (record["model"] != {"registered_name": args.model, "version": args.version}
                    or record["snapshot_id"] != args.snapshot):
                continue
            timestamp = datetime.fromisoformat(record["timestamp"])
            if timestamp.tzinfo is None:
                raise ValueError("Observation timestamp requires a timezone")
            periods[int(timestamp >= split)].append(record)
    if not all(periods):
        parser.error("Both reference and current periods need observations")
    if any(feature not in row["features"] for period in periods for row in period for feature in features):
        parser.error("A requested feature was not collected for every observation")

    def summary(period):
        values = np.array([row["probability"] for row in period], dtype=float)
        counts, edges = np.histogram(values, bins=np.linspace(0, 1, 11))
        return {"count": len(period), "prediction": {"mean": float(values.mean()),
                "bin_edges": edges.tolist(), "bin_counts": counts.tolist()}}

    drift = {}
    for feature in features:
        arrays = [np.array([row["features"][feature] if row["features"][feature] is not None else np.nan
                            for row in period], dtype=float) for period in periods]
        drift[feature] = psi(*arrays)
    print(json.dumps({"reference": summary(periods[0]), "current": summary(periods[1]), "drift": drift}))


if __name__ == "__main__":
    main()
