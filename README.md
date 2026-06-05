# Heart Disease Prediction System

End-to-end machine learning pipeline that predicts heart-disease risk from
clinical data. Covers data ingestion, quality checks, EDA, preprocessing,
multi-model training with k-fold cross-validation, MLflow experiment tracking,
model selection, and inference.

**Stack:** Python · scikit-learn · XGBoost · TensorFlow (Keras) · MLflow ·
pandas · NumPy · Matplotlib · Seaborn

## Highlights
- **Leakage-safe pipeline** — preprocessing (impute → scale → one-hot) is fit
  inside each CV fold via an sklearn `ColumnTransformer`/`Pipeline`.
- **Data quality gate** — missing-value, duplicate, and class-balance checks
  run before training.
- **Model bake-off** — Logistic Regression, Random Forest, XGBoost, and a Keras
  neural network compared on accuracy, precision, recall, F1, and AUC-ROC with
  5-fold stratified CV.
- **Experiment tracking** — every run logged to MLflow; the best model (by CV
  AUC-ROC) is exported for serving.
- **Robust data loading** — pulls the UCI Cleveland dataset, with a reproducible
  synthetic fallback so the pipeline runs offline.

## Project layout
```
heart-disease-prediction/
├── src/
│   ├── config.py       # paths, constants, dataset URL
│   ├── data.py         # ingestion + quality report (+ synthetic fallback)
│   ├── preprocess.py   # ColumnTransformer + train/test split
│   ├── eda.py          # summary stats and plots -> reports/
│   ├── models.py       # model factory (incl. Keras MLP wrapper)
│   ├── train.py        # CV, evaluation, MLflow tracking, model selection
│   └── predict.py      # inference with the saved best model
├── requirements.txt
└── README.md
```

## Quickstart
```bash
cd heart-disease-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda        # optional: write EDA plots to reports/
python -m src.train      # train + cross-validate + track + save best model
python -m src.predict    # run inference on sample rows
mlflow ui                # optional: browse experiments at http://localhost:5000
```

## Outputs
- `artifacts/best_model.joblib` — selected pipeline ready for inference
- `reports/metrics.json` — CV and test metrics for every model
- `reports/*.png` — EDA visualizations
- `mlruns/` — MLflow experiment store

## Dataset
[UCI Heart Disease — Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease).
Target is binarized to disease present (1) vs. absent (0).
