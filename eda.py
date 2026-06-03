"""Exploratory data analysis — patterns & trends before modelling.

Produces a handful of plots and a markdown summary so the "explore the data"
step in the workflow is reproducible and visible in the repo. Uses matplotlib
only (no seaborn dependency).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config

EDA_DIR = config.REPORTS_DIR / "eda"


def _attrition_flag(df: pd.DataFrame) -> pd.Series:
    return (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)


def _rate_by_category(df: pd.DataFrame, col: str) -> pd.Series:
    flag = _attrition_flag(df)
    return flag.groupby(df[col]).mean().sort_values(ascending=False)


def _bar(series: pd.Series, title: str, xlabel: str, fname: str) -> None:
    plt.figure(figsize=(7, 4))
    series.plot(kind="bar", color="#c0504d")
    plt.ylabel("Attrition rate")
    plt.xlabel(xlabel)
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(EDA_DIR / fname, dpi=120)
    plt.close()


def run_eda(df: pd.DataFrame) -> str:
    """Generate EDA artefacts; return a short markdown summary string."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    flag = _attrition_flag(df)
    base = flag.mean()

    # 1. Attrition rate by categorical drivers.
    for col, fname in [
        ("OverTime", "rate_by_overtime.png"),
        ("Department", "rate_by_department.png"),
        ("JobSatisfaction", "rate_by_jobsatisfaction.png"),
        ("BusinessTravel", "rate_by_businesstravel.png"),
    ]:
        _bar(_rate_by_category(df, col), f"Attrition rate by {col}", col, fname)

    # 2. Monthly income distribution, stayers vs leavers.
    plt.figure(figsize=(7, 4))
    for label, sub in [("Stay", df[flag == 0]), ("Leave", df[flag == 1])]:
        plt.hist(sub["MonthlyIncome"], bins=30, alpha=0.55, label=label, density=True)
    plt.xlabel("Monthly income")
    plt.ylabel("Density")
    plt.title("Income distribution: stayers vs leavers")
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "income_distribution.png", dpi=120)
    plt.close()

    # 3. Correlation heatmap of numeric features (+ target).
    num = df[config.NUMERIC_FEATURES].copy()
    num["Attrition"] = flag
    corr = num.corr(numeric_only=True)
    plt.figure(figsize=(9, 8))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    plt.yticks(range(len(corr)), corr.columns, fontsize=8)
    plt.title("Numeric feature correlations")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "correlation_heatmap.png", dpi=120)
    plt.close()

    # Markdown summary of the strongest categorical gaps.
    lines = [f"- Overall attrition base rate: **{base:.1%}**"]
    for col in ["OverTime", "BusinessTravel", "Department"]:
        rates = _rate_by_category(df, col)
        hi, lo = rates.index[0], rates.index[-1]
        lines.append(
            f"- **{col}**: highest `{hi}` ({rates.iloc[0]:.1%}) vs "
            f"lowest `{lo}` ({rates.iloc[-1]:.1%})"
        )
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        cols = ", ".join(f"{c} ({v})" for c, v in missing.items())
        lines.append(f"- Missing values handled by imputation in: {cols}")

    summary = "\n".join(lines)
    (EDA_DIR / "eda_summary.md").write_text(
        "# Exploratory Data Analysis\n\n" + summary + "\n\n"
        "Plots: `rate_by_*.png`, `income_distribution.png`, "
        "`correlation_heatmap.png` in this folder.\n"
    )
    print(f"[eda] saved plots + summary to {EDA_DIR}")
    return summary


if __name__ == "__main__":
    from .data_prep import load_data

    run_eda(load_data())
