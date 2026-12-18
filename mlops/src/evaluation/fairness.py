import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

FAIRNESS_ATTRIBUTES = ("age", "gender")
DAYS_PER_YEAR = 365
AGE_BINS = [0, 30, 40, 50, 60, 200]
AGE_LABELS = ["<30", "30-39", "40-49", "50-59", "60+"]


def age_groups(days_birth: pd.Series) -> pd.Series:
    """Age bands from raw or normalized DAYS_BIRTH offsets, with ages in [0, 200) years."""
    years = days_birth.abs() / DAYS_PER_YEAR
    return pd.cut(years, AGE_BINS, right=False, labels=AGE_LABELS)


def fairness_report(
    y_true: np.ndarray, y_proba: np.ndarray, groups: pd.Series, threshold: float
) -> pd.DataFrame:
    """Per-group approval statistics at a fixed threshold (approve when y_proba < threshold).

    Returns a frame indexed by group with columns n, approval_rate, good_approval_rate
    (P(approved | y=0), the equal opportunity rate of good borrowers) and auc.
    A group with a single class has auc = NaN and a warning; rows with a missing group are dropped.
    """
    frame = pd.DataFrame({
        "y": np.asarray(y_true),
        "p": np.asarray(y_proba, dtype=float),
        "group": np.asarray(groups),
    })
    frame["group"] = frame["group"].where(pd.notna(frame["group"]))
    frame["approved"] = frame["p"] < threshold

    rows = {}
    for name, part in frame.dropna(subset=["group"]).groupby("group", observed=True, sort=True):
        good = part.loc[part["y"] == 0, "approved"]
        if part["y"].nunique() < 2:
            logger.warning(f"Fairness group '{name}' has a single class in y_true (n={len(part)}): auc is NaN")
            auc = np.nan
        else:
            auc = float(roc_auc_score(part["y"], part["p"]))
        rows[name] = {
            "n": len(part),
            "approval_rate": float(part["approved"].mean()),
            "good_approval_rate": float(good.mean()) if len(good) else np.nan,
            "auc": auc,
        }
    report = pd.DataFrame.from_dict(rows, orient="index", columns=["n", "approval_rate", "good_approval_rate", "auc"])
    report.index.name = "group"
    return report


def fairness_summary(report: pd.DataFrame, min_group_size: int) -> dict[str, float]:
    """Disparate impact ratio (min/max approval rate) and equal opportunity gap.

    Groups with n < min_group_size (named in a warning) and NaN rates are excluded from both
    numbers; they stay in the report table. Each metric needs two eligible groups with defined rates.
    An undefined value is NaN.
    """
    small = report.index[report["n"] < min_group_size]
    if len(small):
        logger.warning(
            f"Fairness groups {list(small)} have fewer than {min_group_size} rows and are excluded from the summary"
        )
    kept = report[report["n"] >= min_group_size]
    approval = kept["approval_rate"].dropna()
    good = kept["good_approval_rate"].dropna()
    di_ratio = float(approval.min() / approval.max()) if len(approval) >= 2 and approval.max() > 0 else float("nan")
    eo_gap = float(good.max() - good.min()) if len(good) >= 2 else float("nan")
    return {"di_ratio": di_ratio, "eo_gap": eo_gap}


def select_fair_threshold(y_true, y_proba, attributes, min_group_size, fn_cost, fp_cost, di_min=0.85):
    """Minimize loss over distinct OOF decisions subject to each attribute's DI."""
    scores = np.asarray(y_proba, dtype=float)
    labels = np.asarray(y_true)
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    candidates = np.unique(np.r_[0.0, sorted_scores, 1.0])
    positions = np.searchsorted(sorted_scores, candidates, side="left")
    positives = np.r_[0, np.cumsum(labels[order] == 1)][positions]
    negatives = positions - positives
    losses = fn_cost * positives + fp_cost * (np.count_nonzero(labels == 0) - negatives)
    eligible = np.ones(len(candidates), dtype=bool)
    reasons = {}
    for name, groups in attributes.items():
        series = pd.Series(np.asarray(groups))
        sizes = series.value_counts(dropna=True)
        kept = sizes[sizes >= min_group_size]
        reasons[name] = {"eligible_groups": int(len(kept)), "excluded_groups": int(len(sizes) - len(kept))}
        if len(kept) < 2:
            reasons[name]["reason"] = "Fewer than two eligible groups"
            eligible[:] = False
            continue
        rates = []
        for group, size in kept.items():
            members = (series.to_numpy() == group)[order]
            rates.append(np.r_[0, np.cumsum(members)][positions] / size)
        rates = np.asarray(rates)
        maximum = rates.max(axis=0)
        ratios = np.divide(rates.min(axis=0), maximum, out=np.zeros_like(maximum), where=maximum > 0)
        reasons[name]["undefined_thresholds"] = int(np.count_nonzero(maximum == 0))
        reasons[name]["passing_thresholds"] = int(np.count_nonzero((maximum > 0) & (ratios >= di_min)))
        eligible &= (maximum > 0) & (ratios >= di_min)
    indices = np.flatnonzero(eligible)
    result = {"strategy": "fairness_constrained", "di_min": di_min,
              "min_group_size": min_group_size, "groups": reasons,
              "feasible_thresholds": int(len(indices))}
    if len(indices):
        best = indices[np.argmin(losses[indices])]
        result.update(best_business_threshold=float(candidates[best]), min_business_loss=float(losses[best]),
                      status="selected")
    else:
        result.update(status="no_feasible_threshold", reason="No threshold satisfies both DI constraints")
    return result
