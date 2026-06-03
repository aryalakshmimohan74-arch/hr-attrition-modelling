"""Synthetic HR attrition dataset generator.

The schema and value ranges mirror the well-known *IBM HR Analytics Employee
Attrition & Performance* dataset (1,470 rows) so the modelling code can be
pointed at the real Kaggle CSV with no changes. Attrition is sampled from a
logistic model of the features, which bakes in *real, recoverable* drivers
(OverTime, low income, long commute, low satisfaction, junior level, frequent
travel, being single) plus noise — so the trained models and SHAP analysis
have genuine signal to find while nothing is perfectly separable.

Run directly to (re)create ``data/hr_attrition.csv``:

    python -m src.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

N_ROWS = 1470
TARGET_ATTRITION_RATE = 0.16  # matches the ~16% base rate of the IBM dataset


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = N_ROWS, random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    # --- Demographics ------------------------------------------------------
    age = rng.integers(18, 60, size=n)
    gender = rng.choice(["Male", "Female"], size=n, p=[0.6, 0.4])
    marital = rng.choice(
        ["Single", "Married", "Divorced"], size=n, p=[0.32, 0.46, 0.22]
    )
    distance = rng.integers(1, 30, size=n)
    education = rng.integers(1, 6, size=n)  # 1..5
    education_field = rng.choice(
        ["Life Sciences", "Medical", "Marketing", "Technical Degree",
         "Human Resources", "Other"],
        size=n, p=[0.34, 0.27, 0.11, 0.13, 0.05, 0.10],
    )

    # --- Role / org --------------------------------------------------------
    department = rng.choice(
        ["Research & Development", "Sales", "Human Resources"],
        size=n, p=[0.65, 0.30, 0.05],
    )
    job_role = np.empty(n, dtype=object)
    for i, dep in enumerate(department):
        if dep == "Sales":
            job_role[i] = rng.choice(
                ["Sales Executive", "Sales Representative", "Manager"],
                p=[0.6, 0.3, 0.1])
        elif dep == "Human Resources":
            job_role[i] = rng.choice(["Human Resources", "Manager"], p=[0.8, 0.2])
        else:
            job_role[i] = rng.choice(
                ["Research Scientist", "Laboratory Technician",
                 "Healthcare Representative", "Manufacturing Director",
                 "Research Director", "Manager"],
                p=[0.30, 0.28, 0.16, 0.14, 0.07, 0.05])

    job_level = rng.integers(1, 6, size=n)  # 1..5
    business_travel = rng.choice(
        ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
        size=n, p=[0.71, 0.19, 0.10],
    )
    overtime = rng.choice(["Yes", "No"], size=n, p=[0.28, 0.72])

    # --- Tenure (kept internally consistent with age & level) --------------
    total_working_years = np.clip(
        (age - 18) * rng.uniform(0.3, 0.9, size=n) + job_level, 0, 40
    ).round().astype(int)
    years_at_company = np.clip(
        total_working_years * rng.uniform(0.2, 0.9, size=n), 0, None
    ).round().astype(int)
    years_in_role = np.clip(
        years_at_company * rng.uniform(0.2, 0.9, size=n), 0, None
    ).round().astype(int)
    years_since_promo = np.clip(
        years_at_company * rng.uniform(0.0, 0.5, size=n), 0, None
    ).round().astype(int)
    years_with_mgr = np.clip(
        years_at_company * rng.uniform(0.2, 0.9, size=n), 0, None
    ).round().astype(int)
    num_companies = rng.integers(0, 9, size=n)

    # --- Compensation ------------------------------------------------------
    # Income driven by level, tenure and age, with multiplicative noise.
    base_income = 2000 + job_level * 3200 + total_working_years * 180 + age * 40
    monthly_income = np.clip(
        base_income * rng.uniform(0.75, 1.3, size=n), 1009, 20000
    ).round().astype(int)
    daily_rate = rng.integers(102, 1499, size=n)
    percent_hike = rng.integers(11, 26, size=n)
    stock_option = rng.choice([0, 1, 2, 3], size=n, p=[0.43, 0.33, 0.15, 0.09])

    # --- Satisfaction scores (1..4) ---------------------------------------
    job_satisfaction = rng.integers(1, 5, size=n)
    env_satisfaction = rng.integers(1, 5, size=n)
    job_involvement = rng.integers(1, 5, size=n)
    relationship_satisfaction = rng.integers(1, 5, size=n)
    work_life_balance = rng.integers(1, 5, size=n)
    training_times = rng.integers(0, 7, size=n)
    # Performance rating: IBM scale is 3 (Excellent) / 4 (Outstanding).
    performance_rating = rng.choice([3, 4], size=n, p=[0.85, 0.15])

    # --- Latent attrition propensity --------------------------------------
    # Standardise continuous drivers so coefficients are comparable.
    def z(a):
        a = a.astype(float)
        return (a - a.mean()) / (a.std() + 1e-9)

    logit = (
        1.10 * (overtime == "Yes")
        - 0.55 * z(monthly_income)
        + 0.45 * z(distance)
        - 0.40 * z(job_satisfaction)
        - 0.35 * z(env_satisfaction)
        - 0.30 * z(work_life_balance)
        - 0.50 * z(job_level)
        - 0.30 * z(years_at_company)
        + 0.40 * (business_travel == "Travel_Frequently")
        + 0.35 * (marital == "Single")
        - 0.40 * z(age)
        + 0.25 * z(num_companies)
        - 0.30 * z(stock_option)
        + 0.20 * z(years_since_promo)
        + rng.normal(0, 0.7, size=n)  # irreducible noise
    )

    # Shift the intercept so the realised positive rate ~= target.
    target_logodds = np.log(TARGET_ATTRITION_RATE / (1 - TARGET_ATTRITION_RATE))
    logit = logit - logit.mean() + target_logodds
    prob = _sigmoid(logit)
    attrition = np.where(rng.random(n) < prob, "Yes", "No")

    df = pd.DataFrame({
        "EmployeeNumber": np.arange(1, n + 1),
        "Age": age,
        "Gender": gender,
        "MaritalStatus": marital,
        "DistanceFromHome": distance,
        "Education": education,
        "EducationField": education_field,
        "Department": department,
        "JobRole": job_role,
        "JobLevel": job_level,
        "BusinessTravel": business_travel,
        "OverTime": overtime,
        "TotalWorkingYears": total_working_years,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_role,
        "YearsSinceLastPromotion": years_since_promo,
        "YearsWithCurrManager": years_with_mgr,
        "NumCompaniesWorked": num_companies,
        "MonthlyIncome": monthly_income,
        "DailyRate": daily_rate,
        "PercentSalaryHike": percent_hike,
        "StockOptionLevel": stock_option,
        "JobSatisfaction": job_satisfaction,
        "EnvironmentSatisfaction": env_satisfaction,
        "JobInvolvement": job_involvement,
        "RelationshipSatisfaction": relationship_satisfaction,
        "PerformanceRating": performance_rating,
        "WorkLifeBalance": work_life_balance,
        "TrainingTimesLastYear": training_times,
        "Attrition": attrition,
    })

    # Inject realistic missing values so the preprocessing step has real work
    # to do (the imputer in data_prep handles them). Kept out of the columns
    # used for subgroup slicing so those rates stay exact.
    df = _inject_missing(df, rng)
    return df


def _inject_missing(df: pd.DataFrame, rng, frac: float = 0.03) -> pd.DataFrame:
    """Randomly blank ~3% of values in a few non-critical columns."""
    cols = [
        "EnvironmentSatisfaction",
        "RelationshipSatisfaction",
        "DistanceFromHome",
        "NumCompaniesWorked",
    ]
    n = len(df)
    for col in cols:
        mask = rng.random(n) < frac
        df.loc[mask, col] = np.nan
    return df


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(config.DATA_FILE, index=False)
    rate = (df[config.TARGET] == config.POSITIVE_LABEL).mean()
    print(f"Wrote {len(df):,} rows -> {config.DATA_FILE}")
    print(f"Attrition rate: {rate:.1%}")


if __name__ == "__main__":
    main()
