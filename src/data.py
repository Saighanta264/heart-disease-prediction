"""Data ingestion with quality checks.

Downloads the UCI Cleveland heart disease dataset. If the download is not
available (e.g. offline), falls back to a reproducible synthetic dataset with
the same schema so the pipeline always runs end to end.
"""
from __future__ import annotations

import io
import urllib.request

import numpy as np
import pandas as pd

from . import config


def _download_uci() -> pd.DataFrame | None:
    try:
        with urllib.request.urlopen(config.UCI_URL, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as exc:  # noqa: BLE001 - any network/parse failure -> fallback
        print(f"[data] UCI download failed ({exc}); using synthetic fallback.")
        return None
    df = pd.read_csv(io.StringIO(raw), header=None, names=config.COLUMNS, na_values="?")
    return df


def _synthetic(n: int = 920, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Generate a schema-compatible synthetic dataset with realistic signal."""
    rng = np.random.default_rng(seed)
    age = rng.integers(29, 78, n)
    sex = rng.integers(0, 2, n)
    cp = rng.integers(0, 4, n)
    trestbps = rng.normal(131, 17, n).clip(94, 200).round()
    chol = rng.normal(246, 52, n).clip(126, 564).round()
    fbs = (rng.random(n) < 0.15).astype(int)
    restecg = rng.integers(0, 3, n)
    thalach = rng.normal(149, 23, n).clip(71, 202).round()
    exang = rng.integers(0, 2, n)
    oldpeak = rng.gamma(1.5, 0.7, n).clip(0, 6.2).round(1)
    slope = rng.integers(0, 3, n)
    ca = rng.integers(0, 4, n)
    thal = rng.choice([3, 6, 7], n)

    # Latent risk score driving the label, so models can learn real structure.
    risk = (
        0.04 * (age - 54)
        + 0.8 * sex
        + 0.5 * cp
        + 0.02 * (trestbps - 131)
        + 0.004 * (chol - 246)
        - 0.03 * (thalach - 149)
        + 1.1 * exang
        + 0.7 * oldpeak
        + 0.6 * ca
        + rng.normal(0, 1.2, n)
    )
    target = (risk > np.median(risk)).astype(int)

    return pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        "target": target,
    })


def load_raw(force_download: bool = False) -> pd.DataFrame:
    """Return the raw dataframe, caching to data/heart.csv."""
    if config.RAW_CSV.exists() and not force_download:
        return pd.read_csv(config.RAW_CSV)

    df = _download_uci()
    if df is None:
        df = _synthetic()
    else:
        # UCI target is 0-4 (severity); binarize to presence/absence.
        df["target"] = (df["target"].fillna(0) > 0).astype(int)

    df.to_csv(config.RAW_CSV, index=False)
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Basic data quality checks; returned as a dict and printed."""
    report = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_per_col": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_balance": df[config.TARGET].value_counts(normalize=True).round(3).to_dict(),
    }
    print("[data] Quality report:")
    print(f"       rows={report['n_rows']} cols={report['n_cols']} "
          f"duplicates={report['duplicate_rows']}")
    print(f"       target balance={report['target_balance']}")
    miss = {k: v for k, v in report["missing_per_col"].items() if v}
    if miss:
        print(f"       missing values: {miss}")
    return report


if __name__ == "__main__":
    d = load_raw()
    quality_report(d)
    print(d.head())
