# First release: GPU handoff

Task 12 is prepared, not executed. No real model was trained, no real holdout was
scored, no promotion was run and no release was activated. The full training
cycle, gate outcomes, snapshots, release and training `dvc.lock` are still pending.

## Stop before preparing a split

Ten raw files (2,684,261,617 bytes) were independently copied into `mlops/data/raw`
and SHA-256 checked against the source before and after copying. Checksums are in
`raw-sha256.json`; `mlops/data/raw.dvc` records the dataset. The new repository uses
its own `mlops/.dvc/cache`, `cache.type=copy`; neither source data nor its cache is
shared through writable hardlinks. No DVC remote is configured.

**The original `data/processed/holdout_ids.json` is missing.** Neither the source
repository, its complete Task 1 backup, its model/MLflow artifact trees nor its
read-only MLflow database exposed a retained split or a split hash. Historical
train/test feature files are not evidence of a holdout. Preparation stopped
before `split`, features, model fitting or real holdout evaluation. Supply the
retained split from the machine where it was created, or explicitly resolve that
no previous split exists and authorize the first split. Do not silently create a
replacement or claim a newly generated split was retained.

## Move to the GPU machine

Transfer the new repository at the committed revision with Git or a private
archive, plus `mlops/data/raw` separately over a trusted channel (for example
`rsync -a --copy-links SOURCE/mlops/data/raw/ TARGET/mlops/data/raw/`). A Git clone
alone has no raw data, cache, virtual environment or model artifacts. Do not copy
the source repositories' MLflow/Optuna databases, historical models, secrets or
`.venv`. Copy a recovered `holdout_ids.json` separately and preserve its SHA-256
on both machines; the JSON IDs stay out of Git. Keep its original provenance and
parameters alongside the private transfer.

On the destination install uv, Python 3.10, Docker Compose and the appropriate
NVIDIA driver/GPU runtime. From the new repository root:

```sh
cd mlops
uv sync --locked --group dev
uv run --locked dvc config --local cache.dir .dvc/cache
uv run --locked dvc config --local cache.type copy
uv run --locked python - <<'PY'
import hashlib, json
from pathlib import Path
expected = json.loads(Path('../docs/training/raw-sha256.json').read_text())
for name, record in expected.items():
    p = Path('data/raw') / name
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    assert p.stat().st_size == record['bytes'] and h.hexdigest() == record['sha256'], name
print('Raw checksums verified')
PY
uv run --locked dvc add data/raw
uv run --locked dvc dag
```

Do not execute the remaining commands until the missing retained split is
resolved. For a recovered split, first run `uv run --locked dvc repro prepare`,
then verify compatibility *before installing it* (replace the private input path):

```sh
uv run --locked python - /private/path/holdout_ids.json <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
from src.config import load_params
from src.data.split import make_holdout_ids
p = load_params()
frame = pd.read_parquet('data/cache/application_train.parquet')
expected = make_holdout_ids(frame.SK_ID_CURR, frame.TARGET, p['data']['holdout_size'], p['seed']).tolist()
retained_path = Path(sys.argv[1])
retained = json.loads(retained_path.read_text())
assert retained == expected, 'STOP: retained split differs from raw data/current params'
target = Path('data/processed/holdout_ids.json')
assert not target.exists() or target.read_bytes() == retained_path.read_bytes(), 'STOP: destination differs'
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(retained_path.read_bytes())
print('Retained split verified and installed; preserve its transfer SHA-256')
PY
```

A mismatch requires investigation, never overwriting IDs. Preserve the exact
retained bytes and their checksum outside the repository. With a verified
retained split use `uv run --locked dvc commit split` to record its state, then
`uv run --locked dvc repro features`. Confirm the holdout SHA-256 is unchanged.
If the operator instead explicitly authorized a first split, run
`uv run --locked dvc repro split features`, record the generated ID checksum and
its status as a new split before any fitting. On either path use seed 42,
holdout fraction .15, top_n 300, HPO 3 folds/30 trials/3600s and final CV 5 folds
from the committed `params.yaml`. Do not tune these after viewing holdout results.

## Tracking and device selection

Use a fresh platform MLflow server, not historical experiments. From the root,
copy `.env.example` to `.env`, set local secrets/ports, and run `make infra-up`.
Keep infrastructure addresses in the environment. For commands below, set
`MLFLOW_TRACKING_URI` to that server (default host URL `http://127.0.0.1:5000`).
On another GPU host, use a private SSH tunnel to this loopback endpoint or run a
fresh stack on the GPU host and keep that same metadata/artifact volume through
release assembly. Do not expose an unauthenticated server publicly. The HTTP
artifact proxy avoids machine-specific local artifact paths. Download/export
with the same locked source and dependencies on the final platform host.

The committed lock resolves sklearn 1.7.2, LightGBM 4.7.0, XGBoost 3.2.0 and
CatBoost 1.2.10; Linux resolution also includes NCCL CUDA 12 runtime packages.
These packages do not install the host driver. LogReg uses sklearn and runs on **CPU**. Apple Metal/MPS is not supported by
these wrappers. On a suitable Linux/NVIDIA machine, XGBoost maps `--device gpu`
to CUDA (`tree_method=hist`); CatBoost maps it to `task_type=GPU`, device `0`.
LightGBM maps the flag to its OpenCL `gpu` backend, platform/device 0: an ordinary
CPU wheel or CUDA-only build is insufficient. Verify the installed LightGBM was
built with OpenCL GPU support and an OpenCL runtime/device is available; otherwise
choose `--device cpu` for LightGBM. These prerequisites do not follow from the
presence of `nvidia-smi` alone. uv does not install system GPU drivers. Preserve
`uv.lock`; any required custom LightGBM build must be documented (source version,
build flags, toolchain/runtime) and managed through uv, never ad-hoc pip installs.
A failed GPU startup is a failed run, not a successful result; do not swallow it.

After resolving the split and preparing features, **the user runs** from `mlops`:

```sh
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000  # or the private forwarded URL
uv run --locked python -m src.models.train --model logreg --device cpu --trials 30
uv run --locked python -m src.models.train --model lgbm --device gpu --trials 30
uv run --locked python -m src.models.train --model xgb --device gpu --trials 30
uv run --locked python -m src.models.train --model catboost --device gpu --trials 30
```

Use `--device cpu` where required. Default `make train-all` is the four CPU DVC
stages. Do not run it after direct GPU commands: DVC does not know those commands
produced the outputs and may retrain/re-evaluate. After successful direct runs,
record them without running training again using
`uv run --locked dvc commit train@logreg train@lgbm train@xgb train@catboost`.
The run logs preserve actual device parameters; DVC's declared command remains
the reproducible CPU default, so document the direct GPU invocation in the run
record. Commit the resulting DVC lock metadata and genuine metrics only after
reviewing the completed cycle. Optional `--base` requires
`uv run --locked python -m src.features.pipeline_base`; smoke tests cover this
path without requiring four more full runs.

## Promotion, release and activation (after training only)

Verify four new FINISHED final runs/current registered challenger versions and
their provenance, OOF/holdout metrics, thresholds, feature state and bundles.
Then run each gate once, recording exit status 1 as rejection:

```sh
uv run --locked python -m src.models.promote --model logreg
uv run --locked python -m src.models.promote --model lgbm
uv run --locked python -m src.models.promote --model xgb
uv run --locked python -m src.models.promote --model catboost
```

Do not weaken fairness/AUC gates. Release includes only exact challenger versions
whose champion alias matches, excluding rejected current challengers. Bundles
come from each approved version's exact FINISHED run; compatible snapshots are
exported from unlabeled Kaggle application_test. No holdout is scored by release.
Default selection uses ascending `final_oof_business_loss`, descending
`final_oof_roc_auc`, then algorithm name, without holdout optimization.
`compute_all_metrics` does not calculate business loss: training explicitly uses
`evaluate_threshold` on the same OOF predictions at the OOF business threshold,
logging `final_oof_business_loss`, `final_oof_fn`, `final_oof_fp` and
`final_oof_approval_rate`. `holdout_business_loss` is only the frozen-threshold
holdout audit. PR-AUC's exact metric suffix is `average_precision`, not `pr_auc`.

To assemble an inactive, inspectable release from `mlops`:

```sh
uv run --locked python -m src.models.release --release-id first-review
```

Inspect `artifacts/releases/first-review/release.json` from the root. It contains
exact registry versions/run IDs and SHA-256 checksums of the bundle and snapshot
manifests (which bind their payloads). Model versions/releases are immutable.
When ready, from the root use a **new** ID:

```sh
make deploy-models RELEASE_ID=first-production
make up
```

This invokes the same producer with `--activate` and Compose-resolved tracking
URI; staging must fully validate before a single atomic `active` symlink swap.
Serving polls `active/release.json` and validates the complete release before
swapping its in-memory registry. Existing requests retain their captured release;
a failed candidate leaves the previous active release intact. An all-rejected
cycle produces no release and remains incomplete; one approved model supports
predictions with comparison disabled and an explanation. Check serving readiness
and the UI's model availability after activation; no results are asserted here.
All raw data, IDs, caches, databases, bundles and snapshots remain outside Git.
