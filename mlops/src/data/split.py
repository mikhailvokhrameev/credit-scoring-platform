"""Stratified holdout split by SK_ID_CURR, made before any feature selection or encoder fit."""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT, load_params
from src.data.loader import DataLoader

logger = logging.getLogger(__name__)

HOLDOUT_IDS_PATH = ROOT / "data" / "processed" / "holdout_ids.json"
SPLIT_MANIFEST_PATH = ROOT / "data" / "processed" / "split_manifest.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ids_sha256(ids) -> str:
    payload = json.dumps(sorted(int(value) for value in ids), separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def training_targets_sha256(frame) -> str:
    if not frame['TARGET'].isin([0, 1]).all():
        raise ValueError('Training targets must be binary')
    rows = sorted((int(row.SK_ID_CURR), int(row.TARGET)) for row in frame.itertuples(index=False))
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def write_split_manifest(train, holdout_ids, *, seed, holdout_size, source_path, output_path):
    holdout = set(int(value) for value in holdout_ids)
    train_ids = train.loc[~train.SK_ID_CURR.isin(holdout), 'SK_ID_CURR']
    manifest = {
        'version': 2, 'seed': seed, 'holdout_size': holdout_size,
        'source_sha256': file_sha256(source_path),
        'train_ids_sha256': ids_sha256(train_ids), 'holdout_ids_sha256': ids_sha256(holdout),
        'train_targets_sha256': training_targets_sha256(train.loc[~train.SK_ID_CURR.isin(holdout)]),
    }
    Path(output_path).write_text(json.dumps(manifest, indent=2))


def make_holdout_ids(ids: pd.Series, target: pd.Series, size: float, seed: int) -> np.ndarray:
    """Return the sorted SK_ID_CURR of a target-stratified holdout of fraction `size`."""
    _, holdout = train_test_split(
        np.asarray(ids), test_size=size, stratify=np.asarray(target), random_state=seed
    )
    return np.sort(holdout)


def save_ids(ids, path: Path) -> None:
    """Write ids as a JSON list of ints (parent directories are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([int(i) for i in ids]))


def load_ids(path: Path) -> np.ndarray:
    """Read ids written by `save_ids`."""
    return np.asarray(json.loads(Path(path).read_text()), dtype=np.int64)


def load_holdout_ids(path: Path = HOLDOUT_IDS_PATH) -> np.ndarray:
    """Read the holdout ids; FileNotFoundError tells how to create them."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run `python -m src.data.split` first")
    return load_ids(path)


def main() -> None:
    params = load_params()
    loader = DataLoader(raw_dir=str(ROOT / "data" / "raw"), cache_dir=str(ROOT / "data" / "cache"))
    train = loader.load_table("application_train")
    holdout = make_holdout_ids(
        train["SK_ID_CURR"], train["TARGET"], params["data"]["holdout_size"], params["seed"]
    )
    save_ids(holdout, HOLDOUT_IDS_PATH)
    write_split_manifest(
        train, holdout, seed=params['seed'], holdout_size=params['data']['holdout_size'],
        source_path=ROOT / 'data/cache/application_train.parquet', output_path=SPLIT_MANIFEST_PATH,
    )
    logger.info("Saved %d holdout ids to %s", len(holdout), HOLDOUT_IDS_PATH)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    main()
