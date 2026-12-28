"""Run from the repository root with python -m src.components.model_trainer."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import FEATURES, TARGET, make_preprocessor
from src.utils import evaluate


def train():
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    train_df, test_df = map(pd.read_csv, (train_path, test_path))
    X, y = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]
    baseline = DummyClassifier(strategy="most_frequent").fit(X, y)
    model = make_pipeline(make_preprocessor(), HistGradientBoostingClassifier(
        max_iter=100, early_stopping=False, random_state=42))
    model.fit(X, y)
    path = Path("artifacts/diabetes.joblib")
    joblib.dump(model, path, compress=3)
    restored = joblib.load(path)
    report = {
        "train_rows": len(X), "test_rows": len(X_test),
        "majority_baseline": evaluate(baseline, X_test, y_test),
        "hist_gradient_boosting": evaluate(restored, X_test, y_test),
    }
    output = json.dumps(report, indent=2)
    path.with_name("metrics.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
