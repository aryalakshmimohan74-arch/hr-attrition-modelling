"""Loading, train/test splitting and the preprocessing pipeline."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def load_data() -> pd.DataFrame:
    """Load the CSV, generating the synthetic dataset on first run."""
    if not config.DATA_FILE.exists():
        from . import generate_data
        generate_data.main()
    df = pd.read_csv(config.DATA_FILE)
    return df


def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return features ``X`` and a binary 0/1 target ``y``."""
    y = (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)
    X = df.drop(columns=[config.TARGET] + config.DROP_COLS, errors="ignore")
    return X, y


def train_test(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Impute missing values, scale numeric/ordinal columns and one-hot
    encode categoricals.

    Numeric gaps are filled with the median (robust to outliers), categorical
    gaps with the most frequent level. ``handle_unknown="ignore"`` keeps the
    pipeline robust if a category unseen during training appears at score time.
    """
    numeric = config.model_numeric_features()
    categorical = config.CATEGORICAL_FEATURES

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
    )


def feature_names(preprocessor: ColumnTransformer) -> np.ndarray:
    """Human-readable feature names after transformation (for SHAP/plots)."""
    return preprocessor.get_feature_names_out()
