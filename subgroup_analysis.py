"""Sliced performance & fairness view across business-meaningful subgroups.

For each subgroup we report the support, the *actual* attrition rate with a
Wilson 95% confidence interval, and the model's recall/precision within the
slice. Small subgroups produce wide intervals — surfacing that uncertainty is
the point: headline accuracy can hide large gaps between, say, Sales reps and
Research Directors.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from . import config
from .train import FittedModel


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (robust for small n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _tenure_band(years: float) -> str:
    if years <= 2:
        return "0-2 yrs"
    if years <= 5:
        return "3-5 yrs"
    if years <= 10:
        return "6-10 yrs"
    return "10+ yrs"


def _comp_band(income: float, quantiles: pd.Series) -> str:
    if income <= quantiles.loc[0.25]:
        return "Q1 (lowest)"
    if income <= quantiles.loc[0.50]:
        return "Q2"
    if income <= quantiles.loc[0.75]:
        return "Q3"
    return "Q4 (highest)"


def build_subgroups(X_test: pd.DataFrame) -> Dict[str, pd.Series]:
    """Return ``{dimension_name: series_of_subgroup_labels}`` for the test set."""
    income_q = X_test["MonthlyIncome"].quantile([0.25, 0.50, 0.75])
    return {
        "Department": X_test["Department"],
        "TenureBand": X_test["YearsAtCompany"].apply(_tenure_band),
        "CompensationBand": X_test["MonthlyIncome"].apply(
            lambda v: _comp_band(v, income_q)
        ),
        "OverTime": X_test["OverTime"],
    }


def subgroup_report(
    model: FittedModel, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    proba = model.estimator.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = y_test.to_numpy()

    rows = []
    for dim, labels in build_subgroups(X_test).items():
        labels = labels.to_numpy()
        for level in pd.unique(labels):
            mask = labels == level
            n = int(mask.sum())
            actual_pos = int(y[mask].sum())
            lo, hi = wilson_interval(actual_pos, n)
            rows.append({
                "dimension": dim,
                "subgroup": level,
                "support": n,
                "actual_attrition_rate": actual_pos / n if n else float("nan"),
                "attrition_ci95_low": lo,
                "attrition_ci95_high": hi,
                "model_recall": recall_score(
                    y[mask], pred[mask], zero_division=0) if n else float("nan"),
                "model_precision": precision_score(
                    y[mask], pred[mask], zero_division=0) if n else float("nan"),
            })

    table = pd.DataFrame(rows)
    return table.sort_values(
        ["dimension", "actual_attrition_rate"], ascending=[True, False]
    ).reset_index(drop=True)


def save_subgroup_report(table: pd.DataFrame) -> None:
    out = config.REPORTS_DIR / "subgroup_metrics.csv"
    table.to_csv(out, index=False)
    print(f"[subgroup] saved {out}")
