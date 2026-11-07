"""Serializable, fit-only-on-training feature transformations for batch and serving."""

import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src.config import load_params
from src.data.preprocessor import (
    ApplicationPreprocessor,
    CreditCardPreprocessor,
    InstallmentsPreprocessor,
    PassThroughPreprocessor,
    POSCashPreprocessor,
    PreviousPreprocessor,
)
from src.features.application import build_application_features
from src.features.bureau import build_bureau_features
from src.features.credit_card import build_credit_card_features
from src.features.installments import build_installments_features
from src.features.pos_cash import build_pos_cash_features
from src.features.previous import build_previous_features


class SideTableTransformer:
    """Persist rare-category mappings and OHE vocabulary fitted on client fit rows."""

    def __init__(self, preprocessor, threshold):
        self.preprocessor = preprocessor
        self.threshold = threshold

    def fit(self, frame, fit_ids):
        frame = self.preprocessor.fix_anomalies(frame)
        fit = frame.loc[frame.SK_ID_CURR.isin(fit_ids)]
        self.columns = list(frame.columns)
        self.categories = list(frame.select_dtypes(include=["object", "category", "string"]).columns)
        self.top = {
            c: fit[c].value_counts().head(self.threshold).index.tolist()
            for c in self.categories
            if fit[c].nunique() > self.threshold
        }
        self.encoder = None
        self.encoded_columns = []
        if self.categories:
            if fit.empty:
                raise ValueError("No fit rows for categorical side table")
            self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.encoder.fit(self._reduce(fit)[self.categories])
            self.encoded_columns = list(self.encoder.get_feature_names_out(self.categories))
        return self

    def _reduce(self, frame):
        frame = frame.copy()
        for col, top in self.top.items():
            frame[col] = frame[col].astype(object).where(frame[col].isin(top), "Other")
        return frame

    def transform(self, frame):
        frame = self.preprocessor.fix_anomalies(frame)
        missing = set(self.columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing side-table columns: {sorted(missing)}")
        frame = self._reduce(frame[self.columns])
        if self.encoder is None:
            return frame
        encoded = pd.DataFrame(
            (
                np.empty((0, len(self.encoded_columns)))
                if frame.empty
                else self.encoder.transform(frame[self.categories])
            ),
            columns=self.encoded_columns,
            index=frame.index,
        )
        return pd.concat([frame.drop(columns=self.categories), encoded], axis=1)


class FeatureBuilder:
    """Reuse the research builders with immutable fitted preprocessing at inference.

    Returned frames have client ids as index; model inputs never contain identifiers,
    labels or configured exclusions. Pickle/joblib preserves mappings and column order.
    """

    def __init__(self, base=False):
        self.params = load_params()
        self.base = base
        self.app_preprocessor = ApplicationPreprocessor()

    @staticmethod
    def _application(tables):
        if "application" in tables:
            return tables["application"].copy()
        return pd.concat(
            [tables[k] for k in ("application_train", "application_test") if k in tables], ignore_index=True
        )

    @staticmethod
    def _side_tables(tables):
        side = dict(tables)
        mapping = side["bureau"][["SK_ID_BUREAU", "SK_ID_CURR"]].drop_duplicates()
        side["bureau_balance"] = side["bureau_balance"].merge(
            mapping, on="SK_ID_BUREAU", how="inner", validate="many_to_one"
        )
        return side

    def fit(self, tables: dict[str, pd.DataFrame], fit_ids: np.ndarray) -> "FeatureBuilder":
        app = self._application(tables)
        if app.SK_ID_CURR.duplicated().any():
            raise ValueError("Duplicate application client ids")
        fit_ids = np.asarray(fit_ids)
        if not len(fit_ids) or not set(fit_ids).issubset(set(app.SK_ID_CURR)):
            raise ValueError("fit_ids must be nonempty application client ids")
        self.application_columns = [c for c in app if c != "TARGET"]
        cleaned = self.app_preprocessor.fix_anomalies(app)
        self.app_preprocessor.fit_categorical(cleaned[cleaned.SK_ID_CURR.isin(fit_ids)])
        self.side = {}
        if not self.base:
            side = self._side_tables(tables)
            preprocessors = {
                "bureau": PassThroughPreprocessor(),
                "bureau_balance": PassThroughPreprocessor(),
                "previous_application": PreviousPreprocessor(),
                "POS_CASH_balance": POSCashPreprocessor(),
                "credit_card_balance": CreditCardPreprocessor(),
            }
            for name, preprocessor in preprocessors.items():
                self.side[name] = SideTableTransformer(
                    preprocessor, self.params["features"]["cardinality_threshold"]
                ).fit(side[name], fit_ids)
        self.output_columns = None
        result = self.transform(tables, fit_ids)
        self.output_columns = list(result.columns)
        return self

    def history_features(self, tables):
        if self.base:
            return pd.DataFrame(columns=["SK_ID_CURR"])
        tables = self._side_tables(tables)
        encoded = {name: transformer.transform(tables[name]) for name, transformer in self.side.items()}
        cats = {name: t.encoded_columns for name, t in self.side.items()}
        frames = [
            build_bureau_features(encoded["bureau"], encoded["bureau_balance"], cats["bureau_balance"], cats["bureau"]),
            build_previous_features(encoded["previous_application"], cats["previous_application"]),
            build_installments_features(InstallmentsPreprocessor().fix_anomalies(tables["installments_payments"])),
            build_pos_cash_features(encoded["POS_CASH_balance"], cats["POS_CASH_balance"]),
            build_credit_card_features(encoded["credit_card_balance"], cats["credit_card_balance"]),
        ]
        result = frames[0]
        for frame in frames[1:]:
            result = result.merge(frame, on="SK_ID_CURR", how="outer", validate="one_to_one")
        return result

    def transform(self, tables: dict[str, pd.DataFrame], client_ids: np.ndarray) -> pd.DataFrame:
        app = self._application(tables).set_index("SK_ID_CURR", drop=False)
        if app.index.has_duplicates:
            raise ValueError("Duplicate application client ids")
        return self.transform_application(
            app.loc[list(client_ids)].reset_index(drop=True), self.history_features(tables)
        )

    def transform_application(self, application: pd.DataFrame, history_features: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "output_columns"):
            raise RuntimeError("FeatureBuilder is not fitted")
        missing = set(self.application_columns) - set(application.columns)
        if missing:
            raise ValueError(f"Missing application columns: {sorted(missing)}")
        app = application[self.application_columns]
        app = self.app_preprocessor.transform_categorical(self.app_preprocessor.fix_anomalies(app))
        result = build_application_features(app)
        if not self.base:
            overlap = (set(result.columns) & set(history_features.columns)) - {"SK_ID_CURR"}
            if overlap:
                raise ValueError(f"Feature names collide across application and history: {sorted(overlap)}")
            result = result.merge(history_features, on="SK_ID_CURR", how="left", validate="one_to_one")
        result = result.set_index("SK_ID_CURR").drop(columns=self.params["features"]["exclude"], errors="ignore")
        result = result.drop(columns=[c for c in result if c == "TARGET" or c.startswith("SK_ID_")])
        names = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in result.columns]
        if len(names) != len(set(names)):
            raise ValueError("Feature names collide after sanitation")
        result.columns = names
        if self.output_columns is not None:
            missing = set(self.output_columns) - set(result)
            if missing:
                raise ValueError(f"Missing history features: {sorted(missing)}")
            result = result[self.output_columns]
        return result
