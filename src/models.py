"""Model factory.

Each builder returns a full sklearn Pipeline (preprocessor + estimator) so that
preprocessing is fit inside each cross-validation fold, preventing leakage.
The Keras neural network is wrapped in a small sklearn-compatible estimator and
is only offered when TensorFlow is installed.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config
from .preprocess import build_preprocessor


def _pipe(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", estimator)])


class KerasMLP(BaseEstimator, ClassifierMixin):
    """Minimal sklearn wrapper around a Keras feed-forward network."""

    def __init__(self, hidden=(64, 32), dropout=0.3, epochs=60, batch_size=32):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size

    def _build(self, n_features: int):
        import tensorflow as tf

        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(n_features,)))
        for units in self.hidden:
            model.add(tf.keras.layers.Dense(units, activation="relu"))
            model.add(tf.keras.layers.Dropout(self.dropout))
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, X, y):
        import tensorflow as tf

        tf.random.set_seed(config.RANDOM_STATE)
        X = np.asarray(X, dtype="float32")
        self.classes_ = np.unique(y)
        self.model_ = self._build(X.shape[1])
        es = tf.keras.callbacks.EarlyStopping(
            monitor="loss", patience=8, restore_best_weights=True
        )
        self.model_.fit(
            X, np.asarray(y), epochs=self.epochs, batch_size=self.batch_size,
            verbose=0, callbacks=[es],
        )
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float32")
        p = self.model_.predict(X, verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_models() -> dict[str, Pipeline]:
    models = {
        "logistic_regression": _pipe(
            LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)
        ),
        "random_forest": _pipe(
            RandomForestClassifier(
                n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1
            )
        ),
        "xgboost": _pipe(
            XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                random_state=config.RANDOM_STATE, n_jobs=-1,
            )
        ),
    }
    try:
        import tensorflow  # noqa: F401

        models["neural_network"] = _pipe(KerasMLP())
    except Exception as exc:  # noqa: BLE001
        print(f"[models] TensorFlow unavailable, skipping neural_network ({exc}).")
    return models
