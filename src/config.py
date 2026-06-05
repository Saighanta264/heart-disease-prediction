"""Central configuration for the Heart Disease Prediction pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"

for _d in (DATA_DIR, ARTIFACTS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_DIR / "heart.csv"

# UCI Cleveland processed heart disease dataset.
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

# Column names for the processed Cleveland file (no header in the raw file).
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

TARGET = "target"
RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 0.2
