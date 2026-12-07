import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, load_params
from src.data.loader import DataLoader
from src.data.split import load_holdout_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def select_features_ridge(X: pd.DataFrame, y: pd.Series, top_n: int) -> tuple[list[str], pd.DataFrame]:
    """
    Select the `top_n` features by Ridge coefficient magnitude.

    Median imputation, standardisation and Ridge are all fitted on the rows of
    `X` only, so callers must pass fit rows (train without holdout).

    Args:
        X (pd.DataFrame): Numeric feature matrix.
        y (pd.Series): Binary target aligned with X.
        top_n (int): Maximum number of features to select (params.yaml: features.top_n).

    Returns:
        tuple: (selected column names, DataFrame[feature, importance] sorted by
        importance descending).
    """
    X = X.loc[:, X.notna().any()]
    if X.empty:
        raise ValueError('No observed training features available for selection')
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler())
    ])
    X_prepared = pipeline.fit_transform(X)

    selector = SelectFromModel(Ridge(alpha=1.0), max_features=min(top_n, X.shape[1]), threshold=-np.inf)
    selector.fit(X_prepared, y)

    importance = np.abs(selector.estimator_.coef_)
    feature_importance = (
        pd.DataFrame({'feature': X.columns, 'importance': importance})
        .sort_values(by='importance', ascending=False)
        .reset_index(drop=True)
    )
    selected_cols = X.columns[selector.get_support()].tolist()
    return selected_cols, feature_importance


def training_side_tables(tables, train_ids):
    """Keep only training clients' side records, including their bureau balance rows."""
    result = {}
    for name, frame in tables.items():
        if name == 'bureau_balance':
            continue
        if 'SK_ID_CURR' not in frame.columns:
            raise ValueError(f'Cannot isolate training clients in {name}')
        result[name] = frame.loc[frame.SK_ID_CURR.isin(train_ids)].copy()
    if 'bureau_balance' in tables:
        if 'bureau' not in result:
            raise ValueError('bureau_balance requires bureau records')
        bureau_ids = result['bureau'].SK_ID_BUREAU
        result['bureau_balance'] = tables['bureau_balance'].loc[
            tables['bureau_balance'].SK_ID_BUREAU.isin(bureau_ids)
        ].copy()
    return result


class FeatureEngineeringPipeline:
    """Write raw application partitions and tables, without fitted feature state."""

    def __init__(self, use_cache: bool = True):
        """
        Initialize the feature engineering pipeline.
        
        Args:
            use_cache (bool): Whether to use cached parquet files for faster loading.
                            If False, will reload from CSV. Default: True.
        """
        self.params = load_params()
        self.loader = DataLoader(raw_dir=str(ROOT / 'data' / 'raw'), cache_dir=str(ROOT / 'data' / 'cache'))
        self.use_cache = use_cache
        self.output_dir = ROOT / "data" / "processed"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def run(self):
        """Persist reproducible raw inputs; all fitted transforms belong to training."""
        import joblib
        tables = self.loader.load_all(use_cache=self.use_cache)
        train = tables['application_train']
        holdout_ids = load_holdout_ids()
        if not set(holdout_ids).issubset(set(train.SK_ID_CURR)):
            raise ValueError('holdout ids are not in application_train')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        partitions = {
            'train': train.loc[~train.SK_ID_CURR.isin(holdout_ids)],
            'holdout': train.loc[train.SK_ID_CURR.isin(holdout_ids)],
            'test': tables['application_test'].drop(columns='TARGET', errors='ignore'),
        }
        missing = sorted({
            col for col in self.params['features']['protected']
            for frame in partitions.values() if col not in frame
        })
        if missing:
            raise ValueError(f'Protected columns missing from application partitions: {missing}')
        for name, frame in partitions.items():
            frame.to_parquet(self.output_dir / f'{name}_features.parquet', index=False)
        tables = {k: v for k, v in tables.items() if not k.startswith('application')}
        if getattr(self, 'base', False):
            tables = {}
        joblib.dump(tables, self.output_dir / 'tables.joblib')
        joblib.dump(training_side_tables(tables, partitions['train'].SK_ID_CURR),
                    self.output_dir / 'tables_train.joblib')
        return partitions['train'], partitions['holdout'], partitions['test']

if __name__ == "__main__":
    """
    Main entry point for the feature engineering pipeline.
    
    Run this script to execute the complete pipeline:
        python -m src.features.pipeline
    """
    pipeline = FeatureEngineeringPipeline(use_cache=True)
    df = pipeline.run()
    logger.info("Feature engineering pipeline completed successfully!")
