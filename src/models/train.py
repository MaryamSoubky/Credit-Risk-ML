"""Tune the credit risk models, log every run to MLflow and save the pipelines to models/.

Run from the project root:
    python -m src.models.train                   # tunes LightGBM (default)
    python -m src.models.train --model xgboost
    python -m src.models.train --model both
    python -m src.models.train --n-iter 5        # quick smoke test

Tracking: by default runs go to a local SQLite file (mlflow.db). To log to the MLflow
server from docker-compose instead, set MLFLOW_TRACKING_URI=http://localhost:5000.
"""
import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

import joblib
import lightgbm
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import xgboost
from lightgbm import LGBMClassifier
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
from xgboost import XGBClassifier

from src.features.preprocessing import TARGET, build_preprocessor

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="Hint: Inferred schema")

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "credit_risk_clean.csv"
MODELS_DIR = ROOT / "models"

SPLIT_SEED = 29   # train/test split, same as the notebook
CV_SEED = 42      # cross-validation and model seeds
THRESHOLD = 0.5


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=SPLIT_SEED, stratify=y)


def lightgbm_search(cv, n_iter):
    model = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LGBMClassifier(class_weight="balanced", random_state=CV_SEED,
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
    return RandomizedSearchCV(model, params, n_iter=n_iter, scoring="average_precision",
                              cv=cv, random_state=CV_SEED, n_jobs=1, verbose=1)


def xgboost_search(cv, y_train, n_iter):
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    model = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", XGBClassifier(scale_pos_weight=spw, eval_metric="logloss",
                              random_state=CV_SEED, n_jobs=-1)),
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
    return RandomizedSearchCV(model, params, n_iter=n_iter, scoring="average_precision",
                              cv=cv, random_state=CV_SEED, n_jobs=1, verbose=1)


def evaluate(name, model, X_test, y_test):
    """Print and return the test-set metrics at the 0.5 cutoff."""
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    metrics = {
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred),
        "test_recall": recall_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, prob),
        "test_pr_auc": average_precision_score(y_test, prob),
        "test_true_negatives": int(tn),
        "test_false_positives": int(fp),
        "test_false_negatives": int(fn),
        "test_true_positives": int(tp),
    }
    print(f"\n--- {name}: test set ({THRESHOLD} cutoff) ---")
    for key, value in metrics.items():
        label = key.removeprefix("test_")
        print(f"{label:<16}: {value:.3f}" if isinstance(value, float) else f"{label:<16}: {value}")
    return metrics


def data_fingerprint():
    return hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()[:12]


def setup_mlflow(experiment):
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    print(f"MLflow tracking URI: {uri}")


def train_one(name, filename, search, X_train, X_test, y_train, y_test, use_mlflow):
    run = mlflow.start_run(run_name=name) if use_mlflow else None
    try:
        print(f"\nTuning {name}...")
        search.fit(X_train, y_train)
        best = search.best_estimator_  # already refit on the full training set
        best_params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
        print("Best params:", best_params)
        print(f"Best CV PR AUC: {search.best_score_:.3f}")
        metrics = evaluate(name, best, X_test, y_test)
        metrics["cv_pr_auc"] = search.best_score_

        MODELS_DIR.mkdir(exist_ok=True)
        out = MODELS_DIR / filename
        joblib.dump(best, out)
        meta = {
            "model": name,
            "threshold": THRESHOLD,
            "trained_rows": int(len(X_train)),
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
            "best_params": best_params,
            "versions": {
                "scikit-learn": sklearn.__version__,
                "lightgbm": lightgbm.__version__,
                "xgboost": xgboost.__version__,
            },
            "data_sha256_12": data_fingerprint(),
        }
        meta_path = out.with_name(out.stem + ".metadata.json")
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"Saved {out} and {meta_path.name}")

        if use_mlflow:
            mlflow.log_params(best_params)
            mlflow.log_params({
                "model_type": name,
                "n_iter": search.n_iter,
                "cv_folds": search.cv.get_n_splits(),
                "search_scoring": "average_precision",
                "split_seed": SPLIT_SEED,
                "cv_seed": CV_SEED,
                "threshold": THRESHOLD,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "default_rate_train": round(float(y_train.mean()), 4),
            })
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.set_tags({"data_sha256_12": meta["data_sha256_12"], "framework": name.lower()})
            mlflow.log_artifact(str(meta_path))
            # ints as floats so MLflow's inferred schema accepts missing values at inference time
            example = X_train.head(5).astype({c: "float64" for c in X_train.select_dtypes("int").columns})
            mlflow.sklearn.log_model(best, name="model", input_example=example,
                                     serialization_format="cloudpickle")
            print(f"MLflow run id: {run.info.run_id}")
    finally:
        if use_mlflow:
            mlflow.end_run()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", choices=["lightgbm", "xgboost", "both"], default="lightgbm")
    parser.add_argument("--n-iter", type=int, default=30, help="random search candidates per model")
    parser.add_argument("--experiment", default="credit-risk", help="MLflow experiment name")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    args = parser.parse_args()

    use_mlflow = not args.no_mlflow
    if use_mlflow:
        setup_mlflow(args.experiment)

    X_train, X_test, y_train, y_test = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)

    if args.model in ("lightgbm", "both"):
        train_one("LightGBM", "lightgbm_pipeline.joblib", lightgbm_search(cv, args.n_iter),
                  X_train, X_test, y_train, y_test, use_mlflow)
    if args.model in ("xgboost", "both"):
        train_one("XGBoost", "xgboost_pipeline.joblib", xgboost_search(cv, y_train, args.n_iter),
                  X_train, X_test, y_train, y_test, use_mlflow)


if __name__ == "__main__":
    main()
