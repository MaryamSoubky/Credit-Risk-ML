"""Train and tune the credit risk models and save them to models/.

Run from the project root:
    python src/train.py                 # trains LightGBM (default)
    python src/train.py --model xgboost
    python src/train.py --model both
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", message="X does not have valid feature names")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "credit_risk_clean.csv"
MODELS_DIR = ROOT / "models"

TARGET = "loan_status"
NUM_COLS = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
NOMINAL_COLS = ["person_home_ownership", "loan_intent"]
GRADE_COL = ["loan_grade"]
BINARY_COL = ["cb_person_default_on_file"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=29, stratify=y)


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("nom", OneHotEncoder(handle_unknown="ignore"), NOMINAL_COLS),
        ("grade", OrdinalEncoder(categories=[list("ABCDEFG")]), GRADE_COL),
        ("bin", OrdinalEncoder(categories=[["N", "Y"]]), BINARY_COL),
    ])


def lightgbm_search(cv):
    model = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LGBMClassifier(class_weight="balanced", random_state=42,
                               n_jobs=-1, verbose=-1)),
    ])
    params = {
        "clf__n_estimators": [200, 400, 600, 800],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "clf__num_leaves": [15, 31, 50, 70],
        "clf__min_child_samples": [5, 10, 20, 40, 60],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__subsample_freq": [1],
        "clf__colsample_bytree": [0.5, 0.7, 0.9, 1.0],
        "clf__reg_lambda": [0, 1, 5, 10],
    }
    return RandomizedSearchCV(model, params, n_iter=30, scoring="average_precision",
                              cv=cv, random_state=42, n_jobs=1, verbose=1)


def xgboost_search(cv, y_train):
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    model = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", XGBClassifier(scale_pos_weight=spw, eval_metric="logloss",
                              random_state=42, n_jobs=-1)),
    ])
    params = {
        "clf__n_estimators": [200, 400, 600, 800],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__min_child_weight": [1, 3, 5, 10],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__colsample_bytree": [0.5, 0.7, 0.9, 1.0],
        "clf__reg_lambda": [0.1, 1, 5, 10],
    }
    return RandomizedSearchCV(model, params, n_iter=30, scoring="average_precision",
                              cv=cv, random_state=42, n_jobs=1, verbose=1)


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    print(f"\n--- {name}: test set (0.5 cutoff) ---")
    print(f"Accuracy : {accuracy_score(y_test, pred):.3f}")
    print(f"Precision: {precision_score(y_test, pred):.3f}")
    print(f"Recall   : {recall_score(y_test, pred):.3f}")
    print(f"F1       : {f1_score(y_test, pred):.3f}")
    print(f"ROC AUC  : {roc_auc_score(y_test, prob):.3f}")
    print(f"PR AUC   : {average_precision_score(y_test, prob):.3f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lightgbm", "xgboost", "both"],
                        default="lightgbm")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    MODELS_DIR.mkdir(exist_ok=True)

    jobs = []
    if args.model in ("lightgbm", "both"):
        jobs.append(("LightGBM", lightgbm_search(cv), "lightgbm_pipeline.joblib"))
    if args.model in ("xgboost", "both"):
        jobs.append(("XGBoost", xgboost_search(cv, y_train), "xgboost_pipeline.joblib"))

    for name, search, filename in jobs:
        print(f"\nTuning {name}...")
        search.fit(X_train, y_train)
        print("Best params:", search.best_params_)
        print(f"Best CV PR AUC: {search.best_score_:.3f}")

        best = search.best_estimator_  # already refit on the full training set
        evaluate(name, best, X_test, y_test)

        out = MODELS_DIR / filename
        joblib.dump(best, out)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()