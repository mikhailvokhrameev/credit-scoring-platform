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

| Model v1 | Final run ID | OOF ROC-AUC | OOF business loss | Holdout ROC-AUC | Business threshold | Initial gate min DI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LogReg | `1b183dee4d3544f692ecf72614319b50` | 0.768722 | 134707 | 0.773361 | 0.51 | 0.903010 |
| LightGBM | `9c6b56e87ef7474280f3c25ff6c86f34` | 0.781153 | 130143 | 0.786054 | 0.09 | 0.889740 |
| XGBoost | `9ec0b7d91e1e4e1a85e6d9ec808c2924` | 0.783952 | 128863 | 0.788818 | 0.48 | 0.886836 |
| CatBoost | `b39a39c12dc74154a9107c45ab7976cd` | 0.782074 | 128966 | 0.787898 | 0.50 | 0.880829 |

The initial version-specific gates passed using gender alone. The raw holdout
stores `DAYS_BIRTH` as negative day offsets, so the original age banding
assigned no records to age groups. The small gender group `XNA` was excluded
from the fairness summary. The initial metrics, thresholds, bundles and gate
evidence remain in the local MLflow server.

The immutable release manifest includes exact run IDs and checksums. Its default
is XGBoost v1, selected by the release command using comparable OOF business
loss and ROC-AUC. The active release uses a shared snapshot ID across all four
models. Serving, backend and frontend reported healthy; `/api/models/` returned
HTTP 200 and all four versions both directly and through the frontend proxy.
Local MLflow volumes and `artifacts/releases/home-credit-first` must be
preserved; these model packages and data are not stored in Git.

## Fairness follow-up

The promotion gate requires finite disparate-impact ratios (DI) and
equal-opportunity gaps (EO) for both age and gender. Each summary requires at
least two eligible groups. The minimum DI across both attributes must meet the
existing threshold of 0.8. The gate requires EO evidence without applying a
numeric cutoff. Newly assembled registry releases require approval under this
policy.

The audit scored the same 46,127 holdout rows using the four checksummed
release bundles and their original business thresholds. It reproduced each
bundle's holdout ROC-AUC and gender DI before assessing the corrected age
bands. All five age bands met the 30-record minimum.

| Model v1 | Age DI | Age EO gap | Gender DI | Gender EO gap | Corrected DI gate |
| --- | ---: | ---: | ---: | ---: | --- |
| LogReg | 0.569608 | 0.335375 | 0.903010 | 0.055870 | Rejected |
| LightGBM | 0.627959 | 0.299863 | 0.889740 | 0.068344 | Rejected |
| XGBoost | 0.613078 | 0.310268 | 0.886836 | 0.069410 | Rejected |
| CatBoost | 0.599756 | 0.320390 | 0.880829 | 0.072493 | Rejected |

The promotion command also rejected all four exact v1 candidates against
their stored MLflow records because the original age metrics are undefined.
The corrected age DI fails the 0.8 threshold for each candidate. No new
release was activated. The historical release remains active locally for
LoanSight sandbox checks, and task #4 remains open pending an eligible release.

Chromium verified the historical release end to end. The sandbox selected
XGBoost v1 by default, loaded a preset client, returned HTTP 201 from all four
model assessments with the expected version and run ID, and displayed the
assessment history.

DVC now ignores `__pycache__`, `*.pyc` and `*.pyo` in directory
dependencies. A DVC regression test creates bytecode after the first fit and
verifies that DVC can restore the fit output from cache.
The `features` lock was refreshed for the existing outputs. The historical
`fit@*` lock entries still describe the original training runs. DVC will
require a new fit when reproducing those stages with the corrected evaluation
code.

## Training-only fairness research

On 2026-12-13, research run `f36297f9caea4c23a34e8e0891495e85` trained
LogReg with fixed `C=1.0`, three stratified CV folds and seed 42. The research
input identity was
`sha256:b342a71ebda27e72698c907ff4eaf2f1b8efe731c2a9028d2eac86a539dbe8b4`;
the recorded holdout ID file checksum remained the one above. Research mode
used training rows only and did not score the holdout. At its OOF business
threshold of 0.52, OOF ROC-AUC was 0.768052 and business loss was 134711;
age DI was 0.574651 and EO gap 0.336487, while gender DI was 0.906556 and
EO gap 0.056849. The `XNA` gender group had two rows and was excluded by
the 30-row minimum. Tables and metrics are in the local run artifacts and
MLflow. This exploratory result does not pass or substitute for a release
gate; threshold selection and these diagnostics use the same OOF predictions.
Task #4 still needs an eligible candidate and an evaluation protocol that
accounts for the previously observed holdout results.

A second research run, `c91a9acbc7824f859c33fb07e3ba0926`, used the same
training data, folds and fixed parameters but excluded `DAYS_BIRTH` alongside
`CODE_GENDER` from model features. It selected the same OOF threshold, 0.52.
Age DI was 0.582083 and EO gap 0.328259; gender DI was 0.906746 and EO gap
0.056441. OOF ROC-AUC was 0.768255 and business loss 134791. Removing the
direct age field made only a small improvement in this exploratory comparison;
other derived and proxy features remain. This run also did not score the
holdout or produce an approved candidate. Its full configuration is stored
with the local MLflow run.

A third research run, `a1054e5ca52c47ca929488457d0d30d7`, also excluded the
four features directly derived from `DAYS_BIRTH`: `DAYS_EMPLOYED_PERCENT`,
`EMPLOYED_TO_BIRTH_RATIO`, `CAR_TO_BIRTH_RATIO` and `PHONE_TO_BIRTH_RATIO`.
It used the same training data, folds and fixed parameters. At its OOF business
threshold of 0.53, age DI was 0.582930 and EO gap 0.331618; gender DI was
0.911798 and EO gap 0.053951. OOF ROC-AUC was 0.768075 and business loss
134598. The age DI remains far below 0.8, and indirect proxies can remain.
This training-only experiment did not score the holdout or produce an approved
candidate; the complete configuration is stored with its local MLflow run.
