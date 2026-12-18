import argparse
import contextlib
import inspect
import json
import logging
import shutil
import uuid
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.model_selection import StratifiedKFold

from src.config import ROOT, load_params, stable_hash
from src.data.split import file_sha256
from src.evaluation.explainer import ModelExplainer
from src.evaluation.fairness import age_groups, fairness_report, fairness_summary, select_fair_threshold
from src.evaluation.metrics import compute_all_metrics, evaluate_threshold, plot_reliability, reliability_table
from src.features.folds import preparation_fingerprint, prepare_folds
from src.features.pipeline import select_features_ridge, training_side_tables
from src.features.runtime import FeatureBuilder
from src.models.catboost_model import CatBoostModel
from src.models.lgbm_model import LGBMModel
from src.models.logreg_model import LogRegModel
from src.models.progress import Progress, training_stage
from src.models.run_metadata import (
    CANDIDATE_EVALUATION_PROTOCOL,
    RESEARCH_EVALUATION_PROTOCOL,
    THRESHOLDS_ARTIFACT,
)
from src.models.tuner import OptunaHPOTuner, make_study_name
from src.models.xgb_model import XGBModel
from src.monitoring.drift import drift_report, psi
from src.storage import sqlite_initialization_lock

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("mlflow").setLevel(logging.ERROR)

MODEL_REGISTRY = {
    "logreg": LogRegModel,
    "lgbm": LGBMModel,
    "xgb": XGBModel,
    "catboost": CatBoostModel,
}

CHALLENGER_ALIAS = "challenger"
N_LOCAL_EXPLANATIONS = 3
SHAP_SAMPLE_SIZE = 1000
FEATURES_HINT = "run `dvc repro features` first"


def _load_split(data_dir: Path, base: bool) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Read raw application partitions and validate the persisted holdout identity."""
    processed = Path(data_dir) / ("processed_base" if base else "processed")
    required = [processed / "train_features.parquet", processed / "holdout_features.parquet",
                processed / "tables.joblib", processed / "test_features.parquet"]
    required.append(Path(data_dir) / "processed" / "holdout_ids.json")
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {processed}: {FEATURES_HINT}")

    train = pd.read_parquet(processed / "train_features.parquet")
    holdout = pd.read_parquet(processed / "holdout_features.parquet")
    features = [c for c in train if c not in ("SK_ID_CURR", "TARGET")]

    overlap = set(train["SK_ID_CURR"]) & set(holdout["SK_ID_CURR"])
    if overlap:
        raise ValueError(f"Train and holdout overlap in {len(overlap)} SK_ID_CURR values")
    ids = set(json.loads((Path(data_dir) / "processed/holdout_ids.json").read_text()))
    if ids != set(holdout["SK_ID_CURR"]):
        raise ValueError("holdout_features.parquet does not match holdout_ids.json: " + FEATURES_HINT)
    for name, frame in (("train", train), ("holdout", holdout)):
        absent = [c for c in features if c not in frame.columns]
        if absent:
            raise ValueError(f"{name} frame lacks application columns: {absent}")
    return train, holdout, features


def log_explanations(model, X: pd.DataFrame, xai_dir: Path, seed: int) -> None:
    """SHAP global and local explanations of a fitted model, logged to the active run."""
    logger.info("Starting SHAP explainability block...")
    X_sample = X.sample(min(SHAP_SAMPLE_SIZE, len(X)), random_state=seed)
    explainer = ModelExplainer(
        model=model, X_train=X, feature_names=X.columns.tolist(), output_dir=xai_dir, seed=seed
    )

    explainer.compute_global_shap(X_sample=X_sample)
    mlflow.log_artifact(str(xai_dir / "shap_summary_beeswarm.png"), artifact_path="xai/global")
    mlflow.log_artifact(str(xai_dir / "shap_summary_bar.png"), artifact_path="xai/global")

    n_local = min(N_LOCAL_EXPLANATIONS, len(X))
    for i in range(n_local):
        local_path = explainer.explain_local_shap(
            instance=X.iloc[i], save_path=str(xai_dir / f"local_shap_{i}.png")
        )
        mlflow.log_artifact(str(local_path), artifact_path="xai/local")

    importance_path = xai_dir / "shap_feature_importance.csv"
    explainer.get_feature_importance().to_csv(importance_path, index=False)
    mlflow.log_artifact(str(importance_path), artifact_path="xai/global")
    mlflow.log_dict(
        {
            "n_background_samples": len(X),
            "n_explain_samples": len(X_sample),
            "n_local_examples": n_local,
            "max_display": 20,
        },
        "xai_config.json",
    )


def _log_guardrails(
    holdout_df: pd.DataFrame, y_holdout: np.ndarray, p_holdout: np.ndarray,
    threshold: float, min_group_size: int, guardrail_dir: Path,
    *, prefix: str = "holdout", artifact_path: str = "guardrails",
) -> dict[str, float]:
    """Log calibration and fairness summaries for a named prediction set."""
    guardrail_dir.mkdir(parents=True, exist_ok=True)
    reliability = reliability_table(y_holdout, p_holdout)
    reliability.to_csv(guardrail_dir / "reliability.csv", index=False)
    plot_reliability(reliability, guardrail_dir / "reliability.png")

    attributes = {
        "gender": holdout_df["CODE_GENDER"].astype(str),
        "age": age_groups(holdout_df["DAYS_BIRTH"]),
    }
    fairness: dict[str, float] = {}
    for attr, groups in attributes.items():
        report = fairness_report(y_holdout, p_holdout, groups, threshold)
        report.to_csv(guardrail_dir / f"fairness_{attr}.csv")
        summary = fairness_summary(report, min_group_size)
        fairness[f"{prefix}_fairness_{attr}_di_ratio"] = summary["di_ratio"]
        fairness[f"{prefix}_fairness_{attr}_eo_gap"] = summary["eo_gap"]
    ratios = [fairness[f"{prefix}_fairness_{attr}_di_ratio"] for attr in attributes]
    fairness[f"{prefix}_fairness_min_di"] = min(ratios) if all(np.isfinite(ratios)) else float("nan")

    mlflow.log_metrics(fairness)
    mlflow.log_artifacts(str(guardrail_dir), artifact_path=artifact_path)
    if prefix == "holdout":
        mlflow.set_tag("guardrails", "brier,fairness")
    return fairness



def _log_drift(
    X_train: pd.DataFrame, X_test: pd.DataFrame, top_features: list[str],
    train_scores: np.ndarray, test_scores: np.ndarray, psi_alert: float, drift_dir: Path,
) -> dict[str, float]:
    """PSI of the model score and of the top features, train against the Kaggle test surrogate.

    Monitoring only: an alert sets the `drift_alert` tag and a warning, it never fails training.
    """
    drift_dir.mkdir(parents=True, exist_ok=True)
    report = drift_report(X_train, X_test, top_features)
    report.to_csv(drift_dir / "drift_report.csv", index=False)
    drift = {"psi_score": psi(train_scores, test_scores), "psi_max_feature": float(report["psi"].max())}

    alert = drift["psi_score"] > psi_alert
    if alert:
        logger.warning(f"Score drift: PSI={drift['psi_score']:.3f} exceeds the alert level {psi_alert}")
    mlflow.log_metrics(drift)
    mlflow.log_artifacts(str(drift_dir), artifact_path="monitoring")
    mlflow.set_tag("drift_alert", str(alert).lower())
    return drift


def _register_challenger(model_info, registered_name: str) -> str:
    """Point the `challenger` alias of the registered model at the version just logged."""
    version = model_info.registered_model_version
    if version is None:
        client = MlflowClient()
        versions = client.search_model_versions(f"name = '{registered_name}'")
        version = max((v for v in versions if v.run_id == model_info.run_id), key=lambda v: int(v.version)).version
    MlflowClient().set_registered_model_alias(registered_name, CHALLENGER_ALIAS, str(version))
    return str(version)


def initialize_tracking(tracking_uri: str, experiment: str) -> None:
    """Initialize a local tracking store and select its experiment safely across processes."""
    with sqlite_initialization_lock(tracking_uri):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)


def run_training(
    model_name: str,
    params: dict,
    *,
    data_dir: Path,
    artifact_dir: Path,
    trials: int,
    device: str = "cpu",
    base: bool = False,
    register: bool = True,
    resume_study: str | None = None,
    research: bool = False,
    isolated: bool = False,
    fixed_params: dict | None = None,
    fixed_threshold: float | None = None,
    search_space: dict | None = None,
    dvc_outputs: bool = False,
) -> dict[str, float]:
    """HPO and CV on train, refit on the whole train, evaluate on the holdout exactly once.

    Args:
        model_name: key of MODEL_REGISTRY.
        params: loaded params.yaml (seed, costs, folds, MLflow settings, ...).
        data_dir: directory that contains `processed/` (or `processed_base/` when `base`).
        artifact_dir: root of the per-model artifact folders (`<model>_model`, `<model>_base_model`).
        trials: number of Optuna trials; 0 skips HPO.
        device: `cpu` or `gpu`, passed to the models as a base parameter.
        base: train on the base (application table only) feature set.
        register: log the model to the MLflow Registry and set the `challenger` alias.

    Returns:
        Flat metrics: OOF metrics with the `final_oof_` prefix, holdout metrics with `holdout_`,
        drift metrics `psi_score` and `psi_max_feature` (train vs the Kaggle test surrogate).

    Raises:
        FileNotFoundError: if the holdout, the test features (or other pipeline outputs) are missing.
        ValueError: if train and holdout share clients, the holdout does not match its ids, or
            the test features lack a selected feature.
    """
    if resume_study is not None and trials <= 0:
        raise ValueError("Resuming an Optuna study requires a positive trial budget")
    if fixed_params is not None and trials:
        raise ValueError("Fixed parameters cannot be combined with HPO")
    if fixed_threshold is not None and not 0 <= fixed_threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    if dvc_outputs and (not isolated or research):
        raise ValueError("DVC outputs require an isolated candidate run")
    previous_uri = mlflow.get_tracking_uri()  # set_tracking_uri is process-wide state
    try:
        return _run_training(
            model_name, params, data_dir=data_dir, artifact_dir=artifact_dir,
            trials=trials, device=device, base=base, register=register,
            resume_study=resume_study,
            research=research, isolated=isolated,
            fixed_params=fixed_params, fixed_threshold=fixed_threshold, search_space=search_space,
            dvc_outputs=dvc_outputs,
        )
    finally:
        mlflow.set_tracking_uri(previous_uri)


def _run_training(
    model_name: str,
    params: dict,
    *,
    data_dir: Path,
    artifact_dir: Path,
    trials: int,
    device: str = "cpu",
    base: bool = False,
    register: bool = True,
    resume_study: str | None = None,
    research: bool = False,
    isolated: bool = False,
    fixed_params: dict | None = None,
    fixed_threshold: float | None = None,
    search_space: dict | None = None,
    dvc_outputs: bool = False,
) -> dict[str, float]:
    ModelClass = MODEL_REGISTRY[model_name]
    seed = params["seed"]
    fn_cost, fp_cost = params["business"]["fn_cost"], params["business"]["fp_cost"]
    train_cfg = params["train"]
    suffix = "_base" if base else ""

    mode = "base" if base else "full"
    with training_stage(model_name, mode, "load data"):
        processed = Path(data_dir) / ('processed_base' if base else 'processed')
        if research:
            train_df = pd.read_parquet(processed / 'train_features.parquet')
            holdout_df = None
        else:
            train_df, holdout_df, _ = _load_split(data_dir, base)
        tables = joblib.load(processed / ('tables_train.joblib' if research else 'tables.joblib'))
        if research:
            if any(name.startswith('application') for name in tables):
                raise ValueError('Research side tables must not contain application records')
            allowed_tables = training_side_tables(tables, train_df.SK_ID_CURR)
            if any(len(frame) != len(allowed_tables[name]) for name, frame in tables.items()):
                raise ValueError('Research side tables contain records outside the training split')
        test_df = None if research else pd.read_parquet(processed / 'test_features.parquet')
        if not research:
            missing = set(train_df.columns) - {'TARGET'} - set(test_df.columns)
            if missing:
                raise ValueError(f'Missing application columns in test: {sorted(missing)}')
        # Split frames are authoritative; the persisted side tables remain raw.
        tables = {k: v for k, v in tables.items() if not k.startswith('application')}
        tables['application'] = train_df if research else pd.concat([train_df, holdout_df, test_df], ignore_index=True)
        ids = train_df.SK_ID_CURR.to_numpy()
        X = train_df.drop(columns=['TARGET', 'SK_ID_CURR'])
        y = train_df['TARGET']
        y_holdout = None if research else holdout_df['TARGET']
        early_stopping = ModelClass.n_estimators_key is not None

    def split_plan(count):
        return list(StratifiedKFold(n_splits=count, shuffle=True, random_state=seed).split(ids, y))

    def prepare(splits, label):
        with training_stage(model_name, mode, label), Progress('Prepare folds', len(splits)) as progress:
            return prepare_folds(tables, ids, y, params, base=base, early_stopping=early_stopping,
                                 splits=splits, progress_callback=lambda _: progress.update())

    cv_splits = split_plan(params['cv']['n_splits'])
    cv_folds = prepare(cv_splits, f"prepare {len(cv_splits)} CV folds")
    fingerprint_splits = cv_splits
    if trials and params['hpo']['n_splits'] != params['cv']['n_splits']:
        hpo_splits = split_plan(params['hpo']['n_splits'])
        hpo_folds = prepare(hpo_splits, f"prepare {len(hpo_splits)} HPO folds")
        fingerprint_splits = cv_splits + hpo_splits
    else:
        hpo_folds = cv_folds if trials else None
        hpo_splits = cv_splits if trials else None
    study_config = {k: v for k, v in params.items() if k not in ("mlflow", "hpo", "experiment")}
    study_config["hpo"] = {k: v for k, v in params["hpo"].items() if k not in ("trials", "timeout")}
    with training_stage(model_name, mode, 'preparation fingerprint'):
        fingerprint = preparation_fingerprint(
            tables, ids, y, study_config, base, fingerprint_splits, early_stopping=early_stopping
        )
        study_fingerprint = (preparation_fingerprint(
            tables, ids, y, study_config, base, hpo_splits, early_stopping=early_stopping
        ) if trials and hpo_splits is not cv_splits else fingerprint)

    model_dir = Path(artifact_dir) / f"{model_name}{suffix}_model"
    xai_dir = model_dir / "xai"
    if not isolated:
        xai_dir.mkdir(parents=True, exist_ok=True)

    initialize_tracking(params["mlflow"]["tracking_uri"], params["mlflow"]["experiment"])

    base_params = {"device": device, ModelClass.seed_key: seed}
    compatibility = stable_hash({
        "model": model_name, "base": base, "device": device, "config": study_config,
        "split_sha256": params.get('experiment', {}).get('split_sha256'),
        "data_and_splits": study_fingerprint, "space": search_space or inspect.getsource(ModelClass.get_optuna_space),
        "model_implementation": inspect.getsource(inspect.getmodule(ModelClass)),
        "study_data": make_study_name(model_name + suffix, X, y, study_config),
    })
    study_name = resume_study or f"{model_name}{suffix}_{uuid.uuid4().hex}"

    with mlflow.start_run(run_name=f"{model_name}{suffix}"):
        if trials > 0:
            with mlflow.start_run(run_name="HPO", nested=True):
                tuner = OptunaHPOTuner(
                    ModelClass, f"sqlite:///{(ROOT / 'optuna.db').as_posix()}", study_name, seed, base_params,
                    resume=resume_study is not None, compatibility=compatibility,
                    search_space=search_space,
                )
                logger.info(f"Starting {trials} HPO trials for {model_name}...")
                with training_stage(model_name, mode, "HPO"):
                    best_params = tuner.optimize(
                        X, y,
                        n_trials=trials,
                        prepared_folds=hpo_folds,
                        timeout=params["hpo"]["timeout"],
                        cv_kwargs=dict(
                            n_splits=params["hpo"]["n_splits"],
                            seed=seed,
                            early_stopping_rounds=train_cfg["early_stopping_rounds"],
                            es_fraction=train_cfg["early_stopping_fraction"],
                        ),
                    )
                logger.info(f"Best params found: {best_params}")
        else:
            logger.info("Skipping HPO, using %s parameters.", "fixed" if fixed_params is not None else "default")
            best_params = dict(fixed_params or {}) | base_params

        # The base run keeps its metrics on the parent run (compare_models reads it there).
        final_run = contextlib.nullcontext() if base else mlflow.start_run(run_name="Final_Production", nested=True)
        with final_run:
            run_id = mlflow.active_run().info.run_id
            mlflow.set_tags({
                "training_model": model_name,
                "evaluation_protocol": RESEARCH_EVALUATION_PROTOCOL if research else CANDIDATE_EVALUATION_PROTOCOL,
            })
            if not research:
                mlflow.set_tag("holdout_data_sha256", file_sha256(processed / "holdout_features.parquet"))
            data_identity = None
            split_manifest = Path(data_dir) / "processed/split_manifest.json"
            if split_manifest.exists():
                from src.models.experiment import data_version
                data_identity = data_version(Path(data_dir), base=base, research=research)
                declared = params.get('experiment', {}).get('data_version')
                if declared is not None and declared != data_identity:
                    raise ValueError('Prepared data does not match declared data_version')
            if data_identity:
                protocol = {
                    'version': 1,
                    'data': data_identity,
                    'ids': ids.tolist(),
                    'targets': y.tolist(),
                    'folds': [[train.tolist(), valid.tolist()] for train, valid in cv_splits],
                    'fn_cost': fn_cost,
                    'fp_cost': fp_cost,
                    'threshold': {'fixed': fixed_threshold} if fixed_threshold is not None else 'optimized',
                }
                mlflow.set_tags({
                    "data_version": data_identity,
                    "split_sha256": file_sha256(split_manifest.with_name("holdout_ids.json")),
                    "oof_folds_sha256": stable_hash({"ids": protocol["ids"], "folds": protocol["folds"]}),
                    "oof_protocol_id": stable_hash(protocol),
                })
            if isolated:
                model_dir = Path(artifact_dir) / 'runs' / run_id / f"{model_name}{suffix}_model"
                xai_dir = model_dir / 'xai'
                xai_dir.mkdir(parents=True, exist_ok=False)
            logger.info("Run ID: %s; artifacts: %s", run_id, model_dir)
            from src.models.bundle import record_training_config
            record_training_config(params)
            logger.info("Starting %s evaluation", "CV/OOF" if research else "candidate")
            mlflow.log_params({
                "fn_cost": fn_cost, "fp_cost": fp_cost, "top_n": params["features"]["top_n"],
                "seed": seed, "study_name": study_name,
            })

            cv_model = ModelClass(params=best_params)
            with training_stage(model_name, mode, "final cross-validation"), Progress(
                "Final CV folds", params["cv"]["n_splits"]
            ) as cv_progress:
                cv = cv_model.cross_validate(
                    X, y,
                    prepared_folds=cv_folds,
                    n_splits=params["cv"]["n_splits"],
                    seed=seed,
                    early_stopping_rounds=train_cfg["early_stopping_rounds"],
                    es_fraction=train_cfg["early_stopping_fraction"],
                    progress_callback=lambda *_: cv_progress.update(),
                )
            metrics = compute_all_metrics(y.values, cv.oof, prefix="final_oof_")
            logger.info(
                f"OOF ROC-AUC={metrics['final_oof_roc_auc']:.4f} | "
                f"PR-AUC={metrics['final_oof_average_precision']:.4f}"
            )

            strategy = params.get('experiment', {}).get('threshold_strategy', 'business_loss')
            if research and strategy == 'fairness_constrained':
                thresholds = select_fair_threshold(
                    y.values, cv.oof,
                    {'gender': train_df['CODE_GENDER'].astype(str), 'age': age_groups(train_df['DAYS_BIRTH'])},
                    params['fairness']['min_group_size'], fn_cost, fp_cost,
                )
                thresholds.update(run_id=run_id, data_version=data_identity)
                mlflow.set_tag('threshold_strategy', strategy)
            else:
                thresholds = (cv_model.optimize_threshold(y.values, cv.oof, fn_cost=fn_cost, fp_cost=fp_cost)
                              if fixed_threshold is None else {'best_business_threshold': fixed_threshold})
            mlflow.log_dict(thresholds, THRESHOLDS_ARTIFACT)
            if thresholds.get('status') == 'no_feasible_threshold':
                pd.DataFrame({'SK_ID_CURR': ids, 'probability': cv.oof}).to_parquet(
                    model_dir / 'oof_predictions.parquet', index=False
                )
                (model_dir / 'thresholds.json').write_text(json.dumps(thresholds, indent=2))
                (model_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
                mlflow.log_metrics(metrics)
                raise ValueError('No feasible threshold satisfies the fairness constraints')
            oof_business = evaluate_threshold(
                y.values, cv.oof, thresholds["best_business_threshold"], fn_cost, fp_cost
            )
            metrics |= {f"final_oof_{k}": float(v) for k, v in oof_business.items()}

            if research:
                pd.DataFrame({'SK_ID_CURR': ids, 'probability': cv.oof}).to_parquet(
                    model_dir / 'oof_predictions.parquet', index=False
                )
                metrics |= _log_guardrails(
                    train_df, y.values, cv.oof, thresholds["best_business_threshold"],
                    params["fairness"]["min_group_size"], model_dir / "oof_guardrails",
                    prefix="final_oof", artifact_path="oof_guardrails",
                )
                metrics = {k: float(v) for k, v in metrics.items()}
                mlflow.log_params(best_params)
                mlflow.log_metrics(metrics)
                (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
                (model_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
                (model_dir / "preparation_fingerprint.txt").write_text(fingerprint)
                mlflow.log_artifact(str(model_dir / "preparation_fingerprint.txt"), artifact_path="training")
                logger.info("Research run completed: %s", run_id)
                return metrics

            # Refit on the whole train with the median best iteration of the CV folds
            final_params = dict(best_params) if fixed_params is not None else cv_model.refit_params(cv)
            mlflow.log_params(final_params)
            logger.info("Training final model on the whole train set")
            with training_stage(model_name, mode, "final fit"):
                builder = FeatureBuilder(base=base)
                builder.params = params
                builder.fit(tables, ids)
                full_features = builder.transform(tables, ids)
                feature_cols, importance = select_features_ridge(full_features, y, params['features']['top_n'])
                X = full_features[feature_cols].astype(np.float64)
                X_holdout = builder.transform(tables, holdout_df.SK_ID_CURR.to_numpy())[feature_cols].astype(np.float64)
                X_test = builder.transform(tables, test_df.SK_ID_CURR.to_numpy())[feature_cols].astype(np.float64)
                top_features = [f for f in importance.feature if f in feature_cols][:params['monitoring']['psi_top_k']]
                joblib.dump(builder, model_dir / 'feature_builder.joblib')
                (model_dir / 'selected_features.json').write_text(json.dumps(feature_cols, indent=2))
                importance.to_csv(model_dir / 'feature_importance.csv', index=False)
                (model_dir / 'preparation_fingerprint.txt').write_text(fingerprint)
                final_model = ModelClass(params=final_params).fit(X, y)

            with training_stage(model_name, mode, "evaluation"):
                # The only evaluation on the holdout
                p_holdout = final_model.predict_proba(X_holdout)
                metrics |= compute_all_metrics(y_holdout.values, p_holdout, prefix="holdout_")
                business = evaluate_threshold(
                    y_holdout.values, p_holdout, thresholds["best_business_threshold"], fn_cost, fp_cost
                )
                holdout_business = {f"holdout_{k}": float(v) for k, v in business.items()}
                mlflow.log_metrics(holdout_business)
                metrics |= holdout_business
                metrics |= _log_guardrails(
                    holdout_df, y_holdout.values, p_holdout,
                    thresholds["best_business_threshold"], params["fairness"]["min_group_size"],
                    model_dir / "guardrails",
                )
                # Out-of-fold scores are the train reference: the refit model has seen its own train rows
                metrics |= _log_drift(
                    X, X_test, top_features, cv.oof, final_model.predict_proba(X_test),
                    params["monitoring"]["psi_alert"], model_dir / "monitoring",
                )
                metrics = {k: float(v) for k, v in metrics.items()}
                logger.info(
                    f"Holdout ROC-AUC={metrics['holdout_roc_auc']:.4f} | "
                    f"business loss={metrics['holdout_business_loss']:.1f}"
                )

            with training_stage(model_name, mode, "SHAP"):
                log_explanations(final_model, X, xai_dir, seed)

            with training_stage(model_name, mode, "save results"):
                registered_name = f"credit_scoring_{model_name}{suffix}" if register else None
                model_info = mlflow.sklearn.log_model(
                    sk_model=final_model,
                    name="model",
                    input_example=X.head(5),
                    pyfunc_predict_fn="predict_proba",
                    # skops rejects custom classes
                    serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                    registered_model_name=registered_name,
                )
                if register:
                    version = _register_challenger(model_info, registered_name)
                    logger.info(f"Registered {registered_name} v{version} with alias '{CHALLENGER_ALIAS}'")

                model_path = model_dir / "model.joblib"
                joblib.dump(final_model, model_path)
                (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
                mlflow.log_artifact(str(model_path), artifact_path="model_backup")
                # Background uses training rows only; preserve order and dtypes.
                X.sample(min(params["explainability"]["background_samples"], len(X)), random_state=seed).to_parquet(
                    model_dir / "shap_background.parquet"
                )
                mlflow.log_metrics(metrics)
                from src.models.bundle import REQUIRED, export_bundle
                for name in REQUIRED[:5]:
                    mlflow.log_artifact(str(model_dir / name), artifact_path="inference_state")
                export_bundle(mlflow.active_run().info.run_id, model_dir / "bundle", params)

            if dvc_outputs:
                # DVC tracks these stable paths; the original run directory remains immutable.
                shutil.copytree(model_dir, Path(artifact_dir) / f"{model_name}{suffix}_model", dirs_exist_ok=True)

            logger.info(f"The pipeline for {model_name}{suffix} is successfully completed!")
    return metrics


def parse_args(params: dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline for Credit Scoring Models")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_REGISTRY.keys(),
                        help="Name of the model to train")
    parser.add_argument("--trials", type=int, default=params["hpo"]["trials"],
                        help="Number of the Optuna HPO iterations (default: hpo.trials)")
    parser.add_argument("--folds", type=int, default=params["cv"]["n_splits"],
                        help="Folds number for the final CV (default: cv.n_splits)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu"],
                        help="Device to use for training (cpu or gpu)")
    parser.add_argument("--base", action="store_true",
                        help="Train on the base feature set (data/processed_base)")
    parser.add_argument("--params", type=Path, default=None, help="Path to params.yaml")
    parser.add_argument("--resume-study", help="Explicitly resume a compatible Optuna study by name")
    parser.add_argument("--research", action="store_true", help="CV/OOF only; never read the holdout")
    parser.add_argument("--isolated", action=argparse.BooleanOptionalAction, default=True,
                        help="Save artifacts under a unique MLflow run ID (default: enabled)")
    parser.add_argument("--dvc-outputs", action="store_true", help="Copy an isolated candidate to DVC output paths")
    return parser.parse_args()


def main():
    # --params selects the config that supplies the other defaults, so peek at it first
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--params", type=Path, default=None)
    params = load_params(pre.parse_known_args()[0].params)

    args = parse_args(params)
    params["cv"]["n_splits"] = args.folds
    run_training(
        args.model, params,
        data_dir=ROOT / "data", artifact_dir=ROOT / "artifacts",
        trials=args.trials, device=args.device, base=args.base, resume_study=args.resume_study,
        research=args.research, isolated=args.isolated,
        dvc_outputs=args.dvc_outputs,
    )


if __name__ == "__main__":
    main()
