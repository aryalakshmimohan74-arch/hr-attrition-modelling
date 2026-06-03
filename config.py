"""Central configuration: paths, column groups, and run settings.

Keeping these in one place makes the pipeline easy to retarget at a real
dataset (e.g. the IBM HR Analytics Employee Attrition CSV from Kaggle):
just point ``DATA_FILE`` at it and confirm the column lists below match.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_FILE = DATA_DIR / "hr_attrition.csv"

# --- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# --- Target ----------------------------------------------------------------
TARGET = "Attrition"          # values: "Yes" / "No" in the raw CSV
POSITIVE_LABEL = "Yes"        # the event we are trying to predict

# --- Feature groups --------------------------------------------------------
# Columns the model is NOT allowed to see (identifiers / constants).
DROP_COLS = ["EmployeeNumber"]

NUMERIC_FEATURES = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

# Ordinal satisfaction/level scores are modelled as numeric (1..4 / 0..3 scales).
ORDINAL_FEATURES = [
    "Education",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "WorkLifeBalance",
]

CATEGORICAL_FEATURES = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

# Numeric block fed to the scaler = continuous + ordinal scores.
def model_numeric_features():
    return NUMERIC_FEATURES + ORDINAL_FEATURES


def all_feature_columns():
    return model_numeric_features() + CATEGORICAL_FEATURES
