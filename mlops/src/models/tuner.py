import hashlib
import logging
import time
from typing import Type

import mlflow
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from src.config import stable_hash
from src.models.base import BaseModel
from src.models.progress import Progress
from src.storage import sqlite_initialization_lock

logger = logging.getLogger(__name__)

CONFIG_SECTIONS = ("seed", "features", "hpo", "train")


def data_fingerprint(X: pd.DataFrame, y: pd.Series) -> str:
    """sha256 over the values of X, its column names and the values of y."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    h.update(repr(list(X.columns)).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(y, index=False).values.tobytes())
    return h.hexdigest()


def make_study_name(model_name: str, X: pd.DataFrame, y: pd.Series, params: dict) -> str:
    """Study name unique per model, training data and the config sections that shape HPO."""
    config_hash = stable_hash({k: params[k] for k in CONFIG_SECTIONS})
    return f"{model_name}_{data_fingerprint(X, y)[:8]}_{config_hash[:8]}"


class OptunaHPOTuner:
    """
    Unified Optuna Hyperparameter Optimization Tuner for all BaseModel instances.
    Integrates with SQLite for resume capability and optuna-dashboard.
    New studies must have unique names. Resuming requires an explicit request and a
    matching compatibility fingerprint stored when the study was created.
    """
    def __init__(self, model_class: Type[BaseModel], storage: str, study_name: str, seed: int, base_params: dict,
                 *, resume: bool = False, compatibility: str | None = None, search_space: dict | None = None):
        self.model_class = model_class
        self.storage = storage
        self.study_name = study_name
        self.base_params = base_params
        self.search_space = search_space
        self.seed = seed
        # Optuna creates the SQLite schema on first use; serialize that short step
        # across processes so simultaneous new runs cannot race creating tables.
        with sqlite_initialization_lock(storage):
            if resume:
                self.study = optuna.load_study(
                    study_name=self.study_name, storage=self.storage, sampler=TPESampler(seed=seed)
                )
                if compatibility is None or self.study.user_attrs.get("compatibility") != compatibility:
                    raise ValueError(f"Optuna study {study_name!r} is incompatible with this training configuration")
                return
            self.study = optuna.create_study(
                direction="maximize",
                study_name=self.study_name,
                storage=self.storage,
                load_if_exists=False,
                sampler=TPESampler(seed=seed),
            )
            if compatibility is not None:
                self.study.set_user_attr("compatibility", compatibility)

    def optimize(
        self, X: pd.DataFrame, y: pd.Series, n_trials: int, timeout: int, cv_kwargs: dict, prepared_folds=None
    ) -> dict:
        """
        Executes the optimization loop and returns the best params (usable directly as model params).

        Args:
            X (pd.DataFrame): Training features.
            y (pd.Series): Target variable.
            n_trials (int): Number of trials to run.
            timeout (int): Timeout in seconds.
            cv_kwargs (dict): Keyword args of BaseModel.cross_validate other than X, y.

        Raises:
            RuntimeError: if no trial completed.
        """
        if prepared_folds is not None:
            cv_kwargs = dict(cv_kwargs, prepared_folds=prepared_folds)
        logger.info(f"Starting HPO for {self.model_class.__name__}. Study: {self.study_name}")

        def objective(trial):
            with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
                try:
                    if self.search_space is None:
                        params = self.model_class(dict(self.base_params)).get_optuna_space(trial)
                    else:
                        params = {}
                        for name, spec in self.search_space.items():
                            kind = spec['type']
                            if kind == 'categorical':
                                params[name] = trial.suggest_categorical(name, spec['choices'])
                            elif kind in ('int', 'float'):
                                suggest = trial.suggest_int if kind == 'int' else trial.suggest_float
                                options = {k: spec[k] for k in ('step', 'log') if k in spec}
                                params[name] = suggest(name, spec['low'], spec['high'], **options)
                            else:
                                raise ValueError(f"Unsupported Optuna distribution: {kind}")
                    params |= self.base_params
                    trial.set_user_attr("params", params)
                    mlflow.log_params(params)
                    model = self.model_class(params)
                    with Progress(f"Trial {trial.number} CV folds", cv_kwargs["n_splits"]) as folds:
                        return model.cross_validate(
                            X, y, **dict(cv_kwargs, progress_callback=lambda *_: folds.update())
                        ).mean_auc
                except Exception as e:
                    logger.exception(f"Trial {trial.number} failed")
                    trial.set_user_attr("error", f"{type(e).__name__}: {e}")
                    mlflow.set_tag("status", "failed")
                    raise

        # Persisted trial positions preserve reproducibility when studies resume.
        started = time.monotonic()
        with Progress("HPO trials", n_trials) as trials_progress:
            for _ in range(n_trials):
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    break
                self.study.sampler = TPESampler(seed=self.seed + len(self.study.trials))
                self.study.optimize(objective, n_trials=1, timeout=remaining, catch=(Exception,),
                                    callbacks=[lambda _study, _trial: trials_progress.update()])

        if not any(t.state == TrialState.COMPLETE for t in self.study.trials):
            msg = next((t.user_attrs["error"] for t in self.study.trials if "error" in t.user_attrs), "unknown")
            raise RuntimeError(f"All {n_trials} HPO trials failed; first error: {msg}")

        if mlflow.active_run() is not None:
            self._log_best_results()

        best = self.study.best_trial.user_attrs.get("params", self.study.best_params)
        return best | self.base_params

    def _log_best_results(self):
        """Logs the best parameters and hyperparameter importance to the active MLflow run"""
        logger.info(f"Best Trial: {self.study.best_trial.number} | AUC: {self.study.best_value:.4f}")

        mlflow.log_params({f"best_{k}": v for k, v in self.study.best_params.items()})
        mlflow.log_metric("best_cv_auc", self.study.best_value)

        try:
            importances = optuna.importance.get_param_importances(self.study)
            mlflow.log_dict(importances, "param_importances.json")
        except Exception as e:
            logger.warning(f"Could not calculate param importances: {str(e)}")
