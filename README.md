# HR Attrition — Predictive Modelling, Driver Analysis & Interpretability

Predict employee attrition, explain **why** people leave, and check how the
model behaves **across subgroups** — built with Pandas, scikit-learn, XGBoost
and SHAP.

The repo is fully reproducible: it generates its own IBM-style HR dataset on
first run, so `pip install -r requirements.txt && python main.py` works on a
clean machine with no data download.

---

## What it does

| Stage | Detail |
|-------|--------|
| **Data** | Synthetic 1,470-employee dataset mirroring the IBM HR Analytics schema (incl. performance ratings, with ~3% injected missing values), a realistic ~16% attrition base rate and recoverable drivers (`src/generate_data.py`). Swap in the real Kaggle CSV by pointing `src/config.py:DATA_FILE` at it. |
| **EDA** | Attrition-rate breakdowns (overtime, travel, department, satisfaction), income distributions, correlation heatmap + summary (`src/eda.py` → `reports/eda/`). |
| **Preprocessing** | Median/most-frequent **imputation** for missing values, scaling, and one-hot encoding in a single leak-free `ColumnTransformer`. |
| **Models** | Logistic Regression, Random Forest, XGBoost (auto-falls back to scikit-learn `HistGradientBoosting` if XGBoost isn't installed). |
| **Tuning** | `GridSearchCV` with 5-fold **stratified** cross-validation, optimising **ROC-AUC** (the right objective for imbalanced data). |
| **Evaluation** | Accuracy, precision, recall, F1, ROC-AUC on a held-out test set; confusion matrix; ROC-curve plot. |
| **Driver analysis** | **SHAP** global importances + beeswarm summary on the best tree model; coefficient / permutation-importance fallbacks. |
| **Subgroup slicing** | Metrics sliced by **department, tenure band, compensation band, overtime**, each with a **Wilson 95% confidence interval** on the attrition rate. |
| **Dashboard feed** | `reports/high_risk_employees.csv` — every employee ranked by attrition probability with a High/Medium/Low risk band, ready to load into **Tableau / Excel**. |
| **Report** | `reports/REPORT.md` with headline numbers **plus documented assumptions, confidence ranges and limitations**. |

## Quickstart

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. run the full pipeline
python main.py
```

On first run the dataset is synthesized automatically. Outputs land in
`reports/`:

```
reports/
├── REPORT.md                 # narrative summary (start here)
├── model_metrics.csv         # per-model test metrics
├── subgroup_metrics.csv      # sliced metrics + confidence intervals
├── driver_importance.csv     # ranked attrition drivers
├── high_risk_employees.csv   # dashboard feed: employees ranked by risk
├── roc_curves.png            # ROC comparison
├── shap_summary.png          # SHAP beeswarm (if SHAP installed)
└── eda/                      # EDA plots + eda_summary.md
```

## Project layout

```
hr-attrition-modelling/
├── main.py                  # orchestrates the end-to-end pipeline
├── src/
│   ├── config.py            # paths, feature groups, run settings
│   ├── generate_data.py     # synthetic IBM-style dataset generator
│   ├── eda.py               # exploratory plots + summary
│   ├── data_prep.py         # load, split, impute, encode (ColumnTransformer)
│   ├── train.py             # model zoo + GridSearchCV + cross-validation
│   ├── evaluate.py          # metrics, confusion matrix, ROC curves
│   ├── subgroup_analysis.py # sliced metrics + Wilson intervals
│   └── interpret.py         # SHAP / coefficient / permutation drivers
├── tests/test_pipeline.py   # pytest smoke tests
├── .github/workflows/ci.yml # CI: pytest on Python 3.10–3.12
├── requirements.txt
├── LICENSE                  # MIT
└── .gitignore
```

## Why these choices

- **ROC-AUC over accuracy.** At a ~16% attrition rate, "predict everyone stays"
  already scores ~84% accuracy. Tuning and model selection therefore optimise
  ROC-AUC, and the report leads with recall — *did we actually catch the
  leavers?*
- **Class weighting** (`class_weight="balanced"`) instead of resampling, to keep
  the pipeline simple and leak-free.
- **Confidence ranges everywhere.** CV scores are mean ± std; subgroup rates
  carry Wilson intervals so small slices don't get over-interpreted.
- **Interpretability is first-class.** SHAP shows the direction and magnitude of
  each driver — association, not causation, and the report says so.

## Using the real IBM dataset

1. Download *IBM HR Analytics Employee Attrition & Performance* from Kaggle.
2. Save it as `data/hr_attrition.csv` (or update `DATA_FILE` in `src/config.py`).
3. The column names already match the IBM schema — just run `python main.py`.

## Testing

```bash
pip install pytest
pytest -q
```

## License

[MIT](LICENSE)
