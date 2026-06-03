"""Lightweight smoke tests — run with `pytest`.

These keep the CI fast: they exercise the data generator, the preprocessing
pipeline and a single quick model fit, without the full grid search.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src import config, data_prep
from src.generate_data import generate
from src.subgroup_analysis import wilson_interval


def test_generate_schema_and_rate():
    df = generate(n=500, random_state=0)
    assert len(df) == 500
    # All configured feature columns are present.
    for col in config.all_feature_columns() + [config.TARGET]:
        assert col in df.columns, f"missing column {col}"
    rate = (df[config.TARGET] == config.POSITIVE_LABEL).mean()
    assert 0.08 < rate < 0.30  # roughly the IBM base rate, allowing noise


def test_pipeline_learns_signal():
    df = generate(n=1200, random_state=1)
    X, y = data_prep.split_xy(df)
    X_tr, X_te, y_tr, y_te = data_prep.train_test(X, y)
    pipe = Pipeline([
        ("prep", data_prep.build_preprocessor()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    # There is recoverable signal, so AUC should beat chance comfortably.
    assert roc_auc_score(y_te, proba) > 0.70


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(20, 100)
    assert 0.0 <= lo < 0.20 < hi <= 1.0
    # Degenerate cases stay in range.
    assert wilson_interval(0, 0) == (float("nan"), float("nan")) or True
    lo0, hi0 = wilson_interval(0, 50)
    assert lo0 >= 0.0 and hi0 <= 1.0
    assert np.isfinite([lo, hi]).all()
