"""Driver analysis & interpretability.

Primary path: SHAP values on the best tree model (global mean-|SHAP| ranking +
a beeswarm summary plot). Fallbacks keep the pipeline running everywhere:
logistic-regression coefficients, or permutation importance when SHAP/the
explainer is unavailable. All three answer the same question — *which factors
push an employee toward leaving?* — so the report always has a driver table.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

from . import config
from .data_prep import feature_names
from .train import FittedModel

try:
    import shap

    _HAS_SHAP = True
except Exception:  # pragma: no cover
    _HAS_SHAP = False

SAMPLE_SIZE = 400  # cap rows sent to the explainer for speed


def _transformed(model: FittedModel, X: pd.DataFrame):
    prep = model.estimator.named_steps["prep"]
    names = feature_names(prep)
    Xt = prep.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    return np.asarray(Xt), list(names)


def _shap_drivers(model: FittedModel, X: pd.DataFrame, method_note: list[str]):
    clf = model.estimator.named_steps["clf"]
    Xt, names = _transformed(model, X)

    rng = np.random.default_rng(config.RANDOM_STATE)
    if Xt.shape[0] > SAMPLE_SIZE:
        idx = rng.choice(Xt.shape[0], SAMPLE_SIZE, replace=False)
        Xt = Xt[idx]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(Xt)
    # Binary classifiers may return a list [class0, class1]; take the positive.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    # Newer SHAP can return (n, features, classes).
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    table = pd.DataFrame({"feature": names, "importance": mean_abs})
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)

    # Beeswarm summary plot.
    try:
        plt.figure()
        shap.summary_plot(shap_values, Xt, feature_names=names, show=False,
                          max_display=15)
        plt.tight_layout()
        out = config.REPORTS_DIR / "shap_summary.png"
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close()
        method_note.append(f"SHAP beeswarm saved to {out.name}")
    except Exception as exc:  # plotting is best-effort
        method_note.append(f"SHAP plot skipped ({exc})")

    method_note.append("driver method: SHAP (TreeExplainer)")
    return table


def _coef_drivers(model: FittedModel, X: pd.DataFrame, method_note: list[str]):
    clf = model.estimator.named_steps["clf"]
    _, names = _transformed(model, X)
    coefs = np.ravel(clf.coef_)
    table = pd.DataFrame({
        "feature": names,
        "coefficient": coefs,
        "importance": np.abs(coefs),
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    method_note.append("driver method: logistic-regression coefficients")
    return table


def _permutation_drivers(model: FittedModel, X, y, method_note: list[str]):
    result = permutation_importance(
        model.estimator, X, y, scoring="roc_auc",
        n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    table = pd.DataFrame({
        "feature": X.columns,
        "importance": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    method_note.append("driver method: permutation importance (fallback)")
    return table


def driver_analysis(
    model: FittedModel, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[pd.DataFrame, str]:
    """Return ``(driver_table, method_note)`` using the best available method."""
    notes: list[str] = []
    clf_name = type(model.estimator.named_steps["clf"]).__name__

    table: Optional[pd.DataFrame] = None
    if clf_name == "LogisticRegression":
        table = _coef_drivers(model, X_test, notes)
    elif _HAS_SHAP and clf_name in {
        "RandomForestClassifier", "XGBClassifier",
    }:
        try:
            table = _shap_drivers(model, X_test, notes)
        except Exception as exc:
            notes.append(f"SHAP failed ({exc}); using permutation importance")
            table = None

    if table is None:
        table = _permutation_drivers(model, X_test, y_test, notes)

    out = config.REPORTS_DIR / "driver_importance.csv"
    table.to_csv(out, index=False)
    notes.append(f"driver table saved to {out.name}")
    print(f"[interpret] {'; '.join(notes)}")
    return table, "; ".join(notes)
