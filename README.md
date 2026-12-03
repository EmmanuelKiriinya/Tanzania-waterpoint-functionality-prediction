# Tanzania Waterpoint Functionality Prediction

Predict whether a water point in Tanzania is **functional**, **functional but needs repair**, or **non-functional**, using data about the pump: where it is, how it was built, how it is managed and what kind of water source it uses.

This is a multi-class classification problem with imbalanced classes. The data comes from the Taarifa / Tanzanian Ministry of Water dataset used in the DrivenData *"Pump it Up: Data Mining the Water Table"* competition.

## Project structure

```
.
├── data/
│   ├── raw/
│   │   ├── features.csv        # 59,400 water points × 40 features
│   │   └── labels.csv          # id → status_group (target)
│   └── processed/
│       └── cleaned_data.csv    # 36,764 rows × 16 columns, output of notebook 01
├── morning_notebooks/
│   ├── 01_morning_eda.ipynb    # Loading, EDA, cleaning, feature engineering
│   ├── 02_morning_corr.ipynb   # Post-cleaning EDA and hypothesis testing
│   └── 03_morning_ml.ipynb     # Preprocessing pipelines, model comparison, tuning
├── main.py                     # Placeholder entry point
├── pyproject.toml              # Project metadata and dependencies (uv)
└── uv.lock
```

## Workflow

### 1. EDA and cleaning (`01_morning_eda.ipynb`)
- Merges `features.csv` and `labels.csv` on `id` and checks for duplicates, missing values and category counts.
- Feature engineering:
  - `age`: `date_recorded` year minus `construction_year`
  - `month_recorded`: the month taken from `date_recorded`
- Selects 15 features plus the target:
  `amount_tsh, gps_height, population, age, month_recorded, permit, waterpoint_type_group, source_class, quantity, quality_group, payment_type, management_group, extraction_type_class, region, basin`
- Drops rows with missing `age` (unknown construction year) or `permit`.
- Makes category labels consistent (for example `Wami / Ruvu` becomes `Wami/Ruvu`, and spaces become underscores).
- Saves the result to `data/processed/cleaned_data.csv`.

### 2. Post-cleaning EDA and statistical tests (`02_morning_corr.ipynb`)
- Univariate and bivariate plots of the numerical and categorical features against `status_group`.
- A correlation matrix of the numerical features.
- **Chi-square tests of independence** between each categorical feature and the target (α = 0.05).
- **Kruskal–Wallis** tests (plus ANOVA, for demonstration only, since the features aren't normally distributed) comparing the numerical features across the target classes.

### 3. Modelling (`03_morning_ml.ipynb`)
- A stratified 80/20 train/test split (`random_state=42`), with the target encoded by `LabelEncoder`.
- Preprocessing in a `ColumnTransformer`:
  - numerical features: `StandardScaler`
  - categorical features: `OneHotEncoder(handle_unknown="ignore")`
- Compares these models on **macro F1**: Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, SVM and KNN.
- Handles class imbalance with `class_weight="balanced"` where the model supports it, and with balanced sample weights for XGBoost and LightGBM.
- Tunes Random Forest hyperparameters with `RandomizedSearchCV` and **Optuna**, scored on 5-fold CV macro F1.

## Target distribution (cleaned data)

| Class                     | Count  | Share |
|---------------------------|-------:|------:|
| functional                | 20,721 | ~56%  |
| non_functional            | 13,654 | ~37%  |
| functional_needs_repair   |  2,389 |  ~7%  |

Because `functional_needs_repair` is such a small class, the notebooks use **macro F1** as the main metric instead of accuracy.

## Getting started

Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/).

```bash
# Install dependencies into .venv
uv sync

# Launch Jupyter (it isn't in the project dependencies, so add it first)
uv add --dev jupyter
uv run jupyter lab
```

Run the notebooks in order (01 → 02 → 03). They use relative paths (`../data/...`), so start them from inside `morning_notebooks/`, or open them from Jupyter, which does this by default.

### Dependencies
pandas, scikit-learn, xgboost, lightgbm, optuna, scipy, matplotlib, seaborn (see `pyproject.toml` for versions).

## Next steps
- Run the tuned model on the held-out test set, then save it together with the label encoder (for example with `joblib` into a `models/` directory).
- Try imputing `age` and `permit` instead of dropping the rows, which currently loses about 38% of the data.
- Try more features, such as location (`longitude`/`latitude`), `funder`/`installer` and `scheme_management`.
- Replace the placeholder `main.py` with a training or inference script.
