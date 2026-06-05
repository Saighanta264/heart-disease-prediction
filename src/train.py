"""Train, cross-validate, evaluate and track multiple models with MLflow.

Run:  python -m src.train
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config
from .data import load_raw, quality_report
from .models import build_models
from .preprocess import split_xy, train_test

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import mlflow
    import mlflow.sklearn

    HAS_MLFLOW = True
except Exception:  # noqa: BLE001
    HAS_MLFLOW = False
    print("[train] MLflow unavailable; metrics will be saved to reports/ only.")


def _metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_true, y_proba),
    }


def cross_validate(name, pipe, X, y) -> dict:
    cv = StratifiedKFold(
        n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE
    )
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=None)[:, 1]
    pred = (proba >= 0.5).astype(int)
    m = _metrics(y, pred, proba)
    print(f"[cv] {name:<20} "
          + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    return m


def main() -> None:
    df = load_raw()
    quality_report(df)

    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test(df)

    if HAS_MLFLOW:
        mlflow.set_tracking_uri(f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("heart-disease-prediction")

    results, fitted = {}, {}
    for name, pipe in build_models().items():
        cv_metrics = cross_validate(name, pipe, X_train, y_train)

        pipe.fit(X_train, y_train)
        test_proba = pipe.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= 0.5).astype(int)
        test_metrics = _metrics(y_test, test_pred, test_proba)

        results[name] = {"cv": cv_metrics, "test": test_metrics}
        fitted[name] = pipe

        if HAS_MLFLOW:
            with mlflow.start_run(run_name=name):
                mlflow.log_param("model", name)
                mlflow.log_param("cv_folds", config.N_SPLITS)
                mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    # Select best model by cross-validated AUC-ROC.
    best = max(results, key=lambda n: results[n]["cv"]["auc_roc"])
    print(f"\n[train] Best model by CV AUC-ROC: {best} "
          f"(test AUC={results[best]['test']['auc_roc']:.3f})")

    joblib.dump(fitted[best], config.ARTIFACTS_DIR / "best_model.joblib")
    with open(config.ARTIFACTS_DIR / "best_model.txt", "w") as fh:
        fh.write(best)
    with open(config.REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)

    if HAS_MLFLOW:
        with mlflow.start_run(run_name=f"best_{best}"):
            mlflow.sklearn.log_model(fitted[best], "model", registered_model_name=None)
            mlflow.set_tag("selected_best", best)

    print(f"[train] Saved best model -> {config.ARTIFACTS_DIR / 'best_model.joblib'}")
    print(f"[train] Saved metrics    -> {config.REPORTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
