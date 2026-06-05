"""Exploratory data analysis: saves summary stats and plots to reports/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config
from .data import load_raw


def run() -> None:
    df = load_raw()
    sns.set_theme(style="whitegrid")

    df.describe().to_csv(config.REPORTS_DIR / "summary_stats.csv")

    # Target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x=config.TARGET, data=df, ax=ax)
    ax.set_title("Target distribution (0 = no disease, 1 = disease)")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "target_distribution.png", dpi=120)
    plt.close(fig)

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature correlation")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "correlation_heatmap.png", dpi=120)
    plt.close(fig)

    # Age distribution by target
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="age", hue=config.TARGET, kde=True, ax=ax)
    ax.set_title("Age distribution by target")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "age_by_target.png", dpi=120)
    plt.close(fig)

    print(f"[eda] Saved EDA artifacts to {config.REPORTS_DIR}")


if __name__ == "__main__":
    run()
