# Credit Risk Detection

Predicting whether a loan will default. The project covers the full path from data to a running service: an EDA notebook, five baseline classifiers, tuned XGBoost and LightGBM pipelines with SHAP explanations, experiments logged in **MLflow**, a **containerized FastAPI prediction service** and a **Streamlit demo**.

```mermaid
flowchart LR
    A[data/raw CSV] --> B[Notebook: EDA and cleaning]
    B --> C[data/processed CSV]
    C --> D[src/models/train.py]
    D -->|params, metrics, model| E[(MLflow)]
    D --> F[models/lightgbm_pipeline.joblib]
    F --> G[FastAPI service :8000]
    G --> H[Streamlit demo :8501]
```

## Contents
1. [Problem](#1-problem)
2. [Data](#2-data)
3. [Approach](#3-approach)
4. [Results](#4-results)
5. [Explainability (SHAP)](#5-explainability-shap)
6. [Limitations](#6-limitations)
7. [Quick start](#7-quick-start)
8. [Training and experiment tracking](#8-training-and-experiment-tracking)
9. [Prediction API](#9-prediction-api)
10. [Streamlit demo](#10-streamlit-demo)
11. [Docker](#11-docker)
12. [Tests](#12-tests)
13. [Project structure](#13-project-structure)

## 1. Problem

Lenders lose money when borrowers default. The goal is to predict, from a borrower's profile and loan details, whether a loan will **default** (`loan_status`: 0 = repaid, 1 = default), so that risky applications can be flagged early. This is a binary classification problem with imbalanced classes (about 22% defaults), so recall, precision, F1, ROC AUC and PR AUC matter more than accuracy.

## 2. Data

- **Source:** Credit Risk Dataset (`credit_risk_dataset.csv`), Kaggle
- **Size:** 32,581 rows and 12 columns (32,416 after removing duplicates, 32,411 after outlier cleaning)
- **Target:** `loan_status`, imbalanced at roughly 22% defaults

| Column | Description |
|---|---|
| `person_age` | Borrower age in years |
| `person_income` | Annual income |
| `person_home_ownership` | RENT, OWN, MORTGAGE or OTHER |
| `person_emp_length` | Years employed |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Lender risk grade, A (safest) to G (riskiest) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate (%) |
| `loan_percent_income` | Loan amount divided by income |
| `cb_person_default_on_file` | Past default on credit bureau record (Y/N) |
| `cb_person_cred_hist_length` | Credit history length in years |
| `loan_status` | **Target**: 1 = default |

## 3. Approach

### 3.1 Exploratory data analysis
- Inspected shape, dtypes, summary statistics and unique values.
- Removed **165 duplicate rows**.
- Plotted a correlation heatmap, the target distribution, category counts, default rate per category, numeric features split by target, and scatter plots.

### 3.2 Missing values
- `person_emp_length`: 2.74% missing. `loan_int_rate`: 9.55% missing.
- Missingness in `loan_int_rate` is about 8 to 11% in every loan grade, so it does not appear to depend on grade.
- Filled with the **median**, inside the Pipeline, so medians are learned from training data only.

### 3.3 Outliers
- Rows with age above 100 were removed.
- Employment length above 60 years was treated as an error and set to missing.
- Income was **capped at the 99th percentile** (225,000), which affected 322 rows.

### 3.4 Preprocessing Pipeline
| Columns | Transformation |
|---|---|
| Numeric features | Median imputation, then `StandardScaler` |
| `person_home_ownership`, `loan_intent` | `OneHotEncoder` |
| `loan_grade` | `OrdinalEncoder` (A to G) |
| `cb_person_default_on_file` | `OrdinalEncoder` (N, Y) |

The data is split 80/20 with a stratified `train_test_split`. After encoding there are 19 model features. The pipeline is defined once in `src/features/preprocessing.py`.

### 3.5 Models
- **Baselines:** Logistic Regression, Gaussian Naive Bayes, Random Forest, Gradient Boosting and SVM (RBF).
- **Boosting models:** XGBoost and LightGBM, each tuned with randomized search.

### 3.6 Handling class imbalance
About 22% of loans default, so the models are weighted rather than resampled. No rows are added or removed, and the test set keeps its natural class ratio.

| Model | Method |
|---|---|
| Logistic Regression, Random Forest, SVM, LightGBM | `class_weight="balanced"` |
| Gradient Boosting | Balanced sample weights |
| XGBoost | `scale_pos_weight` = repaid count / default count (about 3.6) |
| Naive Bayes | None |

Other measures: stratified train/test split, stratified 5-fold cross-validation, and tuning scored on average precision (PR AUC), which focuses on the default class. Weighting raises recall at the cost of precision. It does not change how well the model ranks borrowers.

### 3.7 Hyperparameter tuning
XGBoost and LightGBM were tuned with `RandomizedSearchCV` on the training data only: 30 random combinations, 5-fold stratified cross-validation, scored on average precision. The best model was refit on the full training set and evaluated once on the test set.

| Model | Searched | Best settings | Best CV PR AUC |
|---|---|---|---|
| XGBoost | `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda` | 800 trees, learning rate 0.03, depth 6, min child weight 3, subsample 0.6, colsample 1.0, lambda 1 | 0.904 |
| LightGBM | `n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda` | 600 trees, learning rate 0.03, 50 leaves, min child samples 20, subsample 0.8, colsample 0.7, lambda 0 | 0.905 |

The baselines keep fixed settings and were not tuned.

## 4. Results

The tables below come from the notebook run. `src/models/train.py` repeats the tuning for XGBoost and LightGBM with the same split and search settings, and logs each run to MLflow, so its numbers should land close to these but not necessarily match to the last digit.

**5-fold stratified cross-validation (training data, baselines)**

| Model | Recall | F1 | ROC AUC |
|---|---|---|---|
| Logistic Regression | 0.779 | 0.615 | 0.863 |
| Naive Bayes | 0.673 | 0.615 | 0.838 |
| Random Forest | 0.710 | 0.823 | 0.933 |
| Gradient Boosting | 0.722 | 0.827 | 0.937 |
| SVM | 0.771 | 0.739 | 0.909 |

**Held-out test set (6,483 loans, 0.5 probability cutoff)**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| XGBoost (tuned) | 0.924 | 0.846 | 0.800 | 0.822 | **0.952** |
| LightGBM (tuned) | 0.925 | 0.853 | 0.795 | 0.823 | **0.952** |
| Gradient Boosting | 0.901 | 0.754 | 0.809 | 0.781 | 0.942 |
| Random Forest | 0.934 | 0.980 | 0.712 | 0.824 | 0.937 |
| SVM | 0.883 | 0.718 | 0.767 | 0.742 | 0.909 |
| Logistic Regression | 0.796 | 0.522 | 0.786 | 0.627 | 0.869 |
| Naive Bayes | 0.821 | 0.576 | 0.683 | 0.625 | 0.841 |

PR AUC (average precision) on the test set: XGBoost 0.910, LightGBM 0.910, Gradient Boosting 0.893. A model with no skill would score about 0.22, the default rate.

| Model | Missed defaults | False alarms |
|---|---|---|
| XGBoost (tuned) | 283 | 207 |
| LightGBM (tuned) | 291 | 194 |
| Gradient Boosting | 271 | 374 |

**Takeaways**
- **XGBoost and LightGBM** have the best ROC AUC and PR AUC. They are effectively tied, so the service uses LightGBM by default (set `MODEL_PATH` to serve the XGBoost pipeline instead).
- Compared with **Gradient Boosting**, the tuned models catch about the same share of defaults (recall about 0.80) with far fewer false alarms: precision rises from 0.75 to about 0.85.
- **Random Forest** has the highest precision and accuracy but misses more defaults (recall 0.71).
- **Logistic Regression** is a simple, interpretable baseline that still reaches a recall of about 0.79, but it flags many good borrowers as defaults.
- Accuracy alone is misleading with about 78% non-defaults, so recall, precision, F1, ROC AUC and PR AUC are the main metrics.

## 5. Explainability (SHAP)

SHAP values were computed with `TreeExplainer` on the tuned LightGBM classifier, using the preprocessed test set (6,483 loans by 19 features). Values are in log-odds: positive pushes a loan toward default. The notebook includes a bar plot and beeswarm plot for global importance and waterfall plots for individual loans.

Share of total mean absolute SHAP value, with one-hot columns summed back to their original feature:

| Feature | Share |
|---|---|
| `person_income` | 18% |
| `person_home_ownership` | 17% |
| `loan_grade` | 16% |
| `loan_percent_income` | 16% |
| `loan_intent` | 13% |
| `loan_int_rate` | 8% |
| `loan_amnt` | 5% |
| All others | 7% |

SHAP describes how the model uses each feature. It does not show that changing a feature would change a borrower's risk.

## 6. Limitations
- `loan_grade` and `loan_int_rate` are set by the lender, so they partly encode the lender's own risk assessment. Together they account for about a quarter of the SHAP importance.
- Outlier cleaning and the income cap were computed on the full dataset before the split, which is a small leak.
- Capped income no longer exactly matches `loan_percent_income`.
- Only XGBoost and LightGBM were tuned. The baselines use fixed settings, so part of the gap reflects tuning effort.
- All metrics use a 0.5 cutoff. No probability-threshold tuning has been done.
- Class weighting inflates predicted scores, so they should be calibrated before being read as default probabilities. The API therefore returns a `risk_score`, not a probability of default.
- The differences among the top models (about 0.01 AUC) come from a single train/test split.
- Age, income and home ownership are model inputs. No fairness testing has been done.
- The demo is a portfolio project. The model is not validated for real lending decisions.

## 7. Quick start

You need Python 3.12 and, for the containers, Docker with Docker Compose.

```bash
git clone https://github.com/MaryamSoubky/Credit-Risk-ML.git
cd Credit-Risk-ML

python -m venv .venv
.venv\Scripts\activate            # Windows. On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download `credit_risk_dataset.csv` from Kaggle into `data/raw/`, then run the notebook `notebooks/Credit_Risk_Detection.ipynb` from top to bottom. It writes the cleaned data to `data/processed/credit_risk_clean.csv`.

Train the model and start the services:

```bash
python -m src.models.train            # writes models/lightgbm_pipeline.joblib
docker compose up --build
```

| Service | URL |
|---|---|
| Streamlit demo | http://localhost:8501 |
| API and interactive docs | http://localhost:8000/docs |

The trained model is not stored in git (see `.gitignore`), so run the training step before `docker compose up --build`. The API image copies the model file in at build time and the build fails if it is missing.

## 8. Training and experiment tracking

```bash
python -m src.models.train                  # tune LightGBM (default)
python -m src.models.train --model xgboost
python -m src.models.train --model both
python -m src.models.train --n-iter 5       # quick smoke test
python -m src.models.train --no-mlflow      # skip tracking
```

Run it from the project root. The script reads `data/processed/credit_risk_clean.csv`, runs a 30-candidate randomized search with 5-fold stratified cross-validation scored on PR AUC (same as the notebook), prints the test-set metrics and saves the pipeline plus a `*.metadata.json` file (metrics, best parameters, library versions, data hash) into `models/`. The whole search takes a few minutes per model.

**What MLflow records for every run**

| Kind | Logged |
|---|---|
| Parameters | the best hyperparameters, `n_iter`, CV folds, split and CV seeds, threshold, train/test sizes, train default rate |
| Metrics | cross-validated PR AUC; test accuracy, precision, recall, F1, ROC AUC, PR AUC; confusion matrix counts |
| Artifacts | the full fitted pipeline (preprocessing and model), the metadata JSON |
| Tags | model type and a short hash of the training data |

**Viewing the runs.** By default the runs are written to a local SQLite file, `mlflow.db`:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://localhost:5000
```

To use the tracking server from Docker Compose instead:

```bash
docker compose --profile tracking up -d mlflow
# macOS/Linux
MLFLOW_TRACKING_URI=http://localhost:5000 python -m src.models.train --model both
# Windows PowerShell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"; python -m src.models.train --model both
```

Compare runs in the MLflow UI by selecting several and clicking **Compare**. Use `--experiment NAME` to keep a separate set of runs.

## 9. Prediction API

A FastAPI service (`app/main.py`) loads the saved pipeline at startup and scores loan applications.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check and whether the model is loaded |
| GET | `/model-info` | Model name, threshold, test metrics, best parameters, library versions |
| POST | `/predict` | Score one loan |
| POST | `/predict/batch` | Score 1 to 1000 loans |
| GET | `/docs` | Interactive Swagger UI |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 28,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4,
    "loan_intent": "PERSONAL",
    "loan_grade": "D",
    "loan_amnt": 10000,
    "loan_int_rate": 14.5,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5
  }'
```

Example response:

```json
{"risk_score": 0.4453, "predicted_default": false, "threshold": 0.5}
```

Notes:
- `risk_score` is a model score between 0 and 1. It is **not** a calibrated probability of default (see the limitations).
- `person_emp_length` and `loan_int_rate` may be omitted. The pipeline imputes them with the training medians.
- `loan_percent_income` is computed from `loan_amnt / person_income` if you leave it out.
- Invalid input (an unknown grade, an age under 18, and so on) returns HTTP 422 with the reason.
- The cutoff is 0.5 by default. Set the `RISK_THRESHOLD` environment variable to change it.
- If no model file is found, `/health` reports `model_loaded: false` and the prediction endpoints return 503.

To run it without Docker: `uvicorn app.main:app --reload` from the project root. Set `MODEL_PATH` to serve a different pipeline, for example the XGBoost one.

## 10. Streamlit demo

`app/streamlit_app.py` is a small form that sends an application to the API and shows the risk score and whether it crosses the cutoff. It only talks to the API, so the same service could be used by any other client. It reads the API address from the `API_URL` environment variable (default `http://localhost:8000`).

Without Docker, start the API and then:

```bash
streamlit run app/streamlit_app.py
```

## 11. Docker

| File | Image |
|---|---|
| `Dockerfile.api` | FastAPI service on `python:3.12-slim`. Copies in only the app code and the trained pipeline, runs as a non-root user and has a health check. |
| `Dockerfile.ui` | Streamlit demo. Reaches the API at `http://api:8000` on the Compose network. |
| `Dockerfile.mlflow` | Optional MLflow tracking server with a SQLite backend and proxied artifact storage. |
| `docker-compose.yml` | Starts `api` and `ui`. The `ui` service waits for the API health check. `mlflow` only starts with `--profile tracking`. |

Useful commands:

```bash
docker compose up --build              # api + ui
docker compose up -d --build           # same, in the background
docker compose logs -f api
docker compose --profile tracking up -d mlflow
docker compose down
```

Run only the API image:

```bash
docker build -f Dockerfile.api -t credit-risk-api .
docker run --rm -p 8000:8000 credit-risk-api
```

**Keep the library versions in sync.** A saved scikit-learn / LightGBM pipeline only loads reliably with the library versions it was trained with. The training script writes them to `models/lightgbm_pipeline.metadata.json`. After training, pin `scikit-learn` and `lightgbm` in `requirements-api.txt` to those exact versions (for example `scikit-learn==1.7.2`) before building the image.

## 12. Tests

```bash
python -m pytest -q
```

The tests in `tests/test_api.py` start the API in-process and check the health endpoint, a prediction, missing optional fields, input validation, batch scoring, and that a risky application scores higher than a safe one. They are skipped if no trained model exists.

## 13. Project structure

```
.
├── app/
│   ├── main.py                  # FastAPI service
│   └── streamlit_app.py         # Streamlit demo
├── data/
│   ├── raw/                     # original Kaggle CSV (never edited)
│   └── processed/               # cleaned CSV written by the notebook
├── models/                      # saved pipelines and metadata (generated)
├── notebooks/
│   └── Credit_Risk_Detection.ipynb
├── reports/
│   └── figures/                 # plots used in the write-up
├── src/
│   ├── features/preprocessing.py   # columns and preprocessing pipeline
│   ├── models/train.py             # tuning, evaluation, MLflow logging, saving
│   └── visualization/plots.py      # ROC, PR and SHAP plot helpers
├── tests/test_api.py
├── Dockerfile.api
├── Dockerfile.ui
├── Dockerfile.mlflow
├── docker-compose.yml
├── requirements.txt             # full development environment
├── requirements-api.txt         # API image
├── requirements-ui.txt          # Streamlit image
└── README.md
```

## Possible next steps
- Tune the decision threshold to trade precision against recall, ideally from the real cost of a missed default versus a false alarm.
- Calibrate the predicted probabilities, then return a real default probability from the API.
- Try the model without `loan_grade` and `loan_int_rate` to reduce lender-assigned signal.
- Tune the baseline models with the same search for a like-for-like comparison.
- Compare class weighting with resampling such as SMOTE (inside the cross-validation folds).
- Run fairness checks across age and home-ownership groups.
- Register the best model in the MLflow Model Registry and load it from there in the API.

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, matplotlib, seaborn, MLflow, FastAPI, Streamlit, Docker
