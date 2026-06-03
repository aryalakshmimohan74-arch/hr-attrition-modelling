"""Held-out evaluation: metrics, confusion matrices and ROC curves."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

from . import config
from .train import FittedModel


def _predict(model: FittedModel, X) -> tuple[np.ndarray, np.ndarray]:
    proba = model.estimator.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pred, proba


def evaluate_all(
    models: Dict[str, FittedModel], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Return a metrics table (one row per model) on the held-out test set."""
    rows = []
    for name, model in models.items():
        pred, proba = _predict(model, X_test)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
            "cv_roc_auc": model.cv_auc_mean,
        })
    table = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    return table.reset_index(drop=True)


def classification_text(model: FittedModel, X_test, y_test) -> str:
    pred, _ = _predict(model, X_test)
    cm = confusion_matrix(y_test, pred)
    report = classification_report(
        y_test, pred, target_names=["Stay", "Leave"], zero_division=0
    )
    return (
        f"Confusion matrix (rows=true, cols=pred) [Stay, Leave]:\n{cm}\n\n"
        f"{report}"
    )


def plot_roc_curves(models: Dict[str, FittedModel], X_test, y_test) -> None:
    plt.figure(figsize=(6, 6))
    for name, model in models.items():
        _, proba = _predict(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves — held-out test set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    out = config.REPORTS_DIR / "roc_curves.png"
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[eval] saved {out}")


def save_metrics_table(table: pd.DataFrame) -> None:
    out = config.REPORTS_DIR / "model_metrics.csv"
    table.to_csv(out, index=False)
    print(f"[eval] saved {out}")
