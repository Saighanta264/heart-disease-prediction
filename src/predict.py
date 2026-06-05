"""Run inference with the trained best model.

Examples:
    python -m src.predict                 # predicts on 5 sample rows
    python -m src.predict --json '{...}'  # predicts on one JSON record
"""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from . import config
from .data import load_raw
from .preprocess import split_xy


def load_model():
    path = config.ARTIFACTS_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError("Train a model first: python -m src.train")
    return joblib.load(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="Single record as a JSON object of feature:value")
    args = ap.parse_args()

    model = load_model()

    if args.json:
        record = json.loads(args.json)
        X = pd.DataFrame([record])
    else:
        df = load_raw()
        X, _ = split_xy(df)
        X = X.head(5)

    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    for i, (p, pr) in enumerate(zip(pred, proba)):
        label = "DISEASE" if p else "NO DISEASE"
        print(f"row {i}: {label}  (risk probability={pr:.3f})")


if __name__ == "__main__":
    main()
