"""Raw Home Credit scenario contract; DAYS_* values are negative days, not years."""

import numpy as np
import pandas as pd

from src.features.runtime import FeatureBuilder

NUMERIC_FIELDS = frozenset(
    {
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "CNT_FAM_MEMBERS",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    }
)
CATEGORY_FIELDS = frozenset(
    {
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "NAME_FAMILY_STATUS",
        "NAME_EDUCATION_TYPE",
        "NAME_INCOME_TYPE",
    }
)


def apply_overrides(application: pd.DataFrame, overrides: dict, builder: FeatureBuilder) -> pd.DataFrame:
    """Return raw inputs with explicit nulls; no scaling, encoding or history mutation.

    The panel converts displayed years to negative days before sending DAYS_*.
    Categories remain raw until the fitted builder applies its unknown policy.
    """
    unknown = set(overrides) - (NUMERIC_FIELDS | CATEGORY_FIELDS)
    if unknown:
        raise ValueError(f"Unknown override fields: {sorted(unknown)}")
    missing = set(builder.application_columns) - set(application)
    if missing:
        raise ValueError(f"Missing application columns: {sorted(missing)}")
    result = application.copy()
    for key, value in overrides.items():
        if key not in builder.application_columns:
            raise ValueError(f"Override field absent from fitted schema: {key}")
        if value is None:
            result[key] = np.nan
        elif key in NUMERIC_FIELDS:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"Invalid numeric override: {key}")
            if key.startswith("DAYS_") and value > 0:
                raise ValueError(f"{key} requires nonpositive raw days")
            result[key] = value
        else:
            if not isinstance(value, str):
                raise ValueError(f"Invalid category override: {key}")
            # UI labels differ from raw Home Credit flags.
            result[key] = {"Yes": "Y", "No": "N"}.get(value, value) if key.startswith("FLAG_OWN_") else value
    return result


def build_scenario_features(application, overrides, builder, history_features):
    """Recompute application dependencies using frozen, separately supplied history."""
    return builder.transform_application(apply_overrides(application, overrides, builder), history_features)
