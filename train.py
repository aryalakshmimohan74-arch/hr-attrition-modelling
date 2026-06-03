"""Model definitions, hyperparameter tuning and cross-validation.

Three classifiers are tuned with stratified k-fold ``GridSearchCV`` optimising
ROC-AUC (the right objective for imbalanced attrition data — accuracy alone is
misleading at a ~16% base rate). XGBoost is used when installed and otherwise
falls back to scikit-learn's ``HistGradientBoostingClassifier`` so the project
runs without the optional dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from . import config, data_prep

# Optional dependency: prefer XGBoost, degrade gracefully if absent.
try:
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover - depends on environment
    from sklearn.ensemble import HistGradientBoostingClassifier

    _HAS_XGB = False


@dataclass
class FittedModel:
    name: str
    estimator: Pipeline           # full preprocessing + classifier pipeline
    best_params: Dict = field(default_factory=dict)
    cv_auc_mean: float = 0.0
    cv_auc_std: float = 0.0


def _model_zoo():
    """Return ``{name: (classifier, param_grid)}`` keyed on classifier step."""
    rs = config.RANDOM_STATE
    zoo = {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced",
                               random_state=rs),
            {
                "clf__C": [0.05, 0.1, 0.5, 1.0, 2.0],
                "clf__penalty": ["l2"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced_subsample",
                                   random_state=rs, n_jobs=-1),
            {
                "clf__n_estimators": [300, 500],
                "clf__max_depth": [None, 6, 10],
                "clf__min_samples_leaf": [1, 3, 5],
            },
        ),
    }

    if _HAS_XGB:
        zoo["XGBoost"] = (
            XGBClassifier(
                random_state=rs,
                n_jobs=-1,
                eval_metric="logloss",
                tree_method="hist",
            ),
            {
                "clf__n_estimators": [300, 500],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.03, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
        )
    else:  # scikit-learn gradient boosting fallback
        zoo["GradientBoosting"] = (
            HistGradientBoostingClassifier(random_state=rs),
            {
                "clf__max_depth": [None, 4, 6],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_iter": [300, 500],
            },
        )
    return zoo


def train_all(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, FittedModel]:
    """Tune every model with grid search + 5-fold CV; return fitted pipelines."""
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    results: Dict[str, FittedModel] = {}

    for name, (clf, grid) in _model_zoo().items():
        pipe = Pipeline([
            ("prep", data_prep.build_preprocessor()),
            ("clf", clf),
        ])
        search = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        # Independent CV pass on the refit best estimator for a clean estimate.
        scores = cross_val_score(
            search.best_estimator_, X_train, y_train,
            scoring="roc_auc", cv=cv, n_jobs=-1,
        )
        results[name] = FittedModel(
            name=name,
            estimator=search.best_estimator_,
            best_params={k: v for k, v in search.best_params_.items()},
            cv_auc_mean=float(np.mean(scores)),
            cv_auc_std=float(np.std(scores)),
        )
        print(
            f"[train] {name:<18} CV ROC-AUC = "
            f"{results[name].cv_auc_mean:.3f} +/- {results[name].cv_auc_std:.3f}  "
            f"best={results[name].best_params}"
        )

    return results


def select_best(models: Dict[str, FittedModel]) -> FittedModel:
    return max(models.values(), key=lambda m: m.cv_auc_mean)
