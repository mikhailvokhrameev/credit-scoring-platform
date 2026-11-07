import pickle

import numpy as np
import pandas as pd
import pytest

from src.features.runtime import FeatureBuilder


@pytest.fixture
def tables():
    app = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, np.nan],
            "CODE_GENDER": ["F", "M", "X"],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Novel"],
            "AMT_CREDIT": [100.0, 200.0, 300.0],
            "AMT_ANNUITY": [10.0, 20.0, 30.0],
            "AMT_INCOME_TOTAL": [500.0, 600.0, 700.0],
            "AMT_GOODS_PRICE": [90.0, 190.0, 290.0],
            "DAYS_EMPLOYED": [-100.0, -200.0, 365243],
            "DAYS_BIRTH": [-10000] * 3,
            "OWN_CAR_AGE": [np.nan, 0.0, 2.0],
            "DAYS_LAST_PHONE_CHANGE": [-100.0] * 3,
            "EXT_SOURCE_1": [np.nan, 0.5, 0.7],
            "EXT_SOURCE_2": [0.3] * 3,
            "EXT_SOURCE_3": [0.4] * 3,
        }
    )
    return {"application_train": app.iloc[:2], "application_test": app.iloc[2:]}


def test_fit_transform_roundtrip(tables):
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))
    expected = builder.transform(tables, np.array([3, 1]))
    restored = pickle.loads(pickle.dumps(builder))
    pd.testing.assert_frame_equal(expected, restored.transform(tables, np.array([3, 1])))
    assert list(expected.index) == [3, 1]
    assert not {"TARGET", "SK_ID_CURR", "CODE_GENDER"} & set(expected.columns)


def test_transform_never_fits(tables, monkeypatch):
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))

    def forbidden(*args, **kwargs):
        raise AssertionError("transform attempted fit")

    monkeypatch.setattr(builder.app_preprocessor, "fit_categorical", forbidden)
    builder.transform(tables, np.array([3]))


def test_unknown_categories_use_fitted_policy(tables):
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))
    result = builder.transform(tables, np.array([3]))
    assert result.loc[3, "NAME_CONTRACT_TYPE"] == 1
    assert "Novel" not in builder.app_preprocessor.category_mappings["NAME_CONTRACT_TYPE"]


def test_missing_is_not_zero(tables):
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))
    result = builder.transform(tables, np.array([1, 3]))
    assert pd.isna(result.loc[1, "OWN_CAR_AGE"])
    assert pd.isna(result.loc[3, "DAYS_EMPLOYED"])
    with pytest.raises(ValueError, match="Missing application"):
        broken = {k: v.drop(columns="AMT_CREDIT") for k, v in tables.items()}
        builder.transform(broken, np.array([1]))


def test_feature_names_do_not_collide(tables):
    tables = {k: v.assign(**{"a-b": 1, "a b": 2}) for k, v in tables.items()}
    with pytest.raises(ValueError, match="collid"):
        FeatureBuilder(base=True).fit(tables, np.array([1, 2]))


def test_side_table_fit_filters_bureau_balance_through_clients():
    from src.data.preprocessor import PassThroughPreprocessor
    from src.features.runtime import SideTableTransformer

    tables = {
        "bureau": pd.DataFrame({"SK_ID_BUREAU": [10, 20], "SK_ID_CURR": [1, 3]}),
        "bureau_balance": pd.DataFrame({"SK_ID_BUREAU": [10, 10, 20], "STATUS": ["A", "B", "HOLDOUT_ONLY"]}),
    }
    linked = FeatureBuilder._side_tables(tables)["bureau_balance"]
    transformer = SideTableTransformer(PassThroughPreprocessor(), 1).fit(linked, [1])
    assert transformer.top["STATUS"] == ["A"]
    assert "HOLDOUT_ONLY" not in transformer.encoder.categories_[0]
    restored = pickle.loads(pickle.dumps(transformer))
    pd.testing.assert_frame_equal(transformer.transform(linked), restored.transform(linked))


def test_history_and_application_names_cannot_overlap(tables):
    builder = FeatureBuilder(base=True).fit(tables, np.array([1, 2]))
    builder.base = False
    history = pd.DataFrame({"SK_ID_CURR": [3], "AMT_CREDIT": [999.0]})
    with pytest.raises(ValueError, match="collid"):
        builder.transform_application(tables["application_test"], history)


@pytest.fixture
def relational_tables(tables):
    def numeric(names):
        return pd.DataFrame({**{c: [1.0, 2.0] for c in names.split()}, "SK_ID_CURR": [1, 2]})

    tables["bureau"] = numeric(
        "SK_ID_BUREAU DAYS_CREDIT DAYS_CREDIT_ENDDATE AMT_CREDIT_MAX_OVERDUE AMT_CREDIT_SUM AMT_CREDIT_SUM_DEBT"
    )
    tables["bureau"]["CREDIT_ACTIVE"] = ["Active", "Closed"]
    tables["bureau_balance"] = pd.DataFrame(
        {"SK_ID_BUREAU": [1.0, 2.0], "MONTHS_BALANCE": [-1, -2], "STATUS": ["0", "1"]}
    )
    tables["previous_application"] = numeric(
        "AMT_ANNUITY AMT_APPLICATION AMT_CREDIT AMT_DOWN_PAYMENT AMT_GOODS_PRICE "
        "HOUR_APPR_PROCESS_START RATE_DOWN_PAYMENT DAYS_DECISION CNT_PAYMENT"
    )
    tables["installments_payments"] = numeric(
        "NUM_INSTALMENT_VERSION AMT_PAYMENT AMT_INSTALMENT DAYS_ENTRY_PAYMENT DAYS_INSTALMENT"
    )
    tables["POS_CASH_balance"] = numeric("MONTHS_BALANCE SK_DPD SK_DPD_DEF")
    tables["credit_card_balance"] = numeric("MONTHS_BALANCE AMT_BALANCE AMT_CREDIT_LIMIT_ACTUAL")
    tables["credit_card_balance"]["SK_ID_PREV"] = [10001, 20002]
    tables["previous_application"]["NAME_CONTRACT_STATUS"] = ["Approved", "Refused"]
    tables["POS_CASH_balance"]["NAME_CONTRACT_STATUS"] = ["Active", "Completed"]
    tables["credit_card_balance"]["NAME_CONTRACT_STATUS"] = ["Active", "Completed"]
    return tables


def test_all_tables_roundtrip_and_online_application(relational_tables):
    tables = relational_tables
    builder = FeatureBuilder().fit(tables, np.array([1, 2]))
    expected = builder.transform(tables, np.array([3, 1]))
    restored = pickle.loads(pickle.dumps(builder))
    pd.testing.assert_frame_equal(expected, restored.transform(tables, np.array([3, 1])))
    online = restored.transform_application(tables["application_test"], restored.history_features(tables))
    pd.testing.assert_frame_equal(expected.loc[[3]], online)
    assert pd.isna(online.loc[3, "BURO_AMT_CREDIT_SUM_MEAN"])


def test_credit_card_identifiers_are_not_model_features(relational_tables):
    from src.features.credit_card import build_credit_card_features

    raw = relational_tables["credit_card_balance"].drop(columns="NAME_CONTRACT_STATUS")
    aggregated = build_credit_card_features(raw, [])
    assert not any("SK_ID_" in c for c in aggregated.columns)
    builder = FeatureBuilder().fit(relational_tables, np.array([1, 2]))
    result = builder.transform(relational_tables, np.array([1, 3]))
    assert not any("SK_ID_" in c for c in result.columns)


@pytest.mark.parametrize(
    "empty_table",
    [
        None,
        "bureau",
        "bureau_balance",
        "previous_application",
        "installments_payments",
        "POS_CASH_balance",
        "credit_card_balance",
    ],
)
def test_transform_schema_correct_empty_histories(relational_tables, empty_table):
    builder = FeatureBuilder().fit(relational_tables, np.array([1, 2]))
    empty = {
        k: v.iloc[:0].copy() if not k.startswith("application") and empty_table in (None, k) else v
        for k, v in relational_tables.items()
    }
    restored = pickle.loads(pickle.dumps(builder))
    result = restored.transform(empty, np.array([3]))
    assert list(result.columns) == builder.output_columns
    history = [c for c in result if c.startswith(("BURO_", "PREV_", "INS_", "POS_", "CC_"))]
    assert history
    assert result[history].isna().all().all()


def test_absent_active_vocabulary_preserves_roundtrip_schema(relational_tables):
    relational_tables['bureau']['CREDIT_ACTIVE'] = ['Closed', 'Active']
    builder = FeatureBuilder().fit(relational_tables, np.array([1]))
    expected = builder.transform(relational_tables, np.array([2]))
    restored = pickle.loads(pickle.dumps(builder))
    pd.testing.assert_frame_equal(expected, restored.transform(relational_tables, np.array([2])))
    assert 'CREDIT_ACTIVE_Active' not in builder.side['bureau'].encoded_columns
    assert pd.isna(expected.loc[2, 'BURO_LAST_ACTIVE_DAYS_CREDIT_MAX'])
    broken = {k: v.drop(columns='CREDIT_ACTIVE') if k == 'bureau' else v
              for k, v in relational_tables.items()}
    with pytest.raises(ValueError, match='Missing side-table columns'):
        restored.transform(broken, np.array([2]))
