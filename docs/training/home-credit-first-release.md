# Home Credit first release

Release `home-credit-first` was built and activated locally on 2026-12-13 from
four FINISHED MLflow runs. The ten raw files match `raw-sha256.json`; the
retained stratified holdout SHA-256 is
`a323ce11501eaa55618c51eafab55173bb39308542752f07f1171d72d5305d74`.
The split is the new split documented in [gpu-handoff.md](gpu-handoff.md), not
an independently retained historical holdout. Training used CPU, seed 42,
three HPO folds, up to 30 trials with a 3600-second timeout and five final CV
folds. XGBoost completed 18 HPO trials within the timeout. The earlier XGBoost
attempt was interrupted during fold preparation before holdout evaluation.

| Model v1 | Final run ID | OOF ROC-AUC | OOF business loss | Holdout ROC-AUC | Business threshold | Gate min DI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LogReg | `1b183dee4d3544f692ecf72614319b50` | 0.768722 | 134707 | 0.773361 | 0.51 | 0.903010 |
| LightGBM | `9c6b56e87ef7474280f3c25ff6c86f34` | 0.781153 | 130143 | 0.786054 | 0.09 | 0.889740 |
| XGBoost | `9ec0b7d91e1e4e1a85e6d9ec808c2924` | 0.783952 | 128863 | 0.788818 | 0.48 | 0.886836 |
| CatBoost | `b39a39c12dc74154a9107c45ab7976cd` | 0.782074 | 128966 | 0.787898 | 0.50 | 0.880829 |

All four version-specific gates passed on 2026-12-13. For every model the age
disparate-impact and equal-opportunity measures were undefined and excluded
from the minimum; the reported gate minimum therefore reflects gender only.
This is a material limitation of the fairness evidence, not a passing age audit.
The small gender group `XNA` was excluded from the fairness summary. Metrics,
thresholds, bundles and gate evidence remain in the local MLflow server.

The immutable release manifest includes exact run IDs and checksums. Its default
is XGBoost v1, selected by the release command using comparable OOF business
loss and ROC-AUC. The active release uses a shared snapshot ID across all four
models. Serving, backend and frontend reported healthy; `/api/models/` returned
HTTP 200 and all four versions both directly and through the frontend proxy.
Local MLflow volumes and `artifacts/releases/home-credit-first` must be
preserved; these model packages and data are not stored in Git.

Review limitation: the DVC source-directory dependencies in this run's lock
include generated Python bytecode. Their hashes can differ in a clean checkout
or after imports, so DVC may consider the training stages stale. Preserve the
MLflow runs and do not rerun holdout evaluation merely to refresh the lock.
