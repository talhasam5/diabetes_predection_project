"""Run from the project root with python -m src.components.model_trainer."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import FEATURES, TARGET, make_preprocessor
from src.utils import evaluate

OUT = Path("artifacts")


def candidates():
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=14,
                                                 random_state=42, n_jobs=2),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, early_stopping=False, random_state=42),
        "xgboost": XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                                 tree_method="hist", random_state=42, n_jobs=2),
    }


def train():
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    train_df, test_df = map(pd.read_csv, (train_path, test_path))
    X, y = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    pipelines, scores = {}, {}
    for name, estimator in candidates().items():
        model = make_pipeline(make_preprocessor(), estimator)
        result = cross_validate(model, X, y, cv=cv, error_score="raise",
                                scoring=["f1", "average_precision", "roc_auc"])
        scores[name] = {k[5:]: values.tolist() for k, values in result.items()
                        if k.startswith("test_")}
        print(name, np.mean(scores[name]["f1"]), flush=True)
        pipelines[name] = model.fit(X, y)

    winner = max(scores, key=lambda name: np.mean(scores[name]["f1"]))
    joblib.dump(pipelines[winner], OUT / "diabetes.joblib", compress=3)
    pipelines[winner] = joblib.load(OUT / "diabetes.joblib")
    report = {"train_rows": len(X), "test_rows": len(X_test),
              "selected": winner, "cv": scores}
    for name, model in pipelines.items():
        report[name] = evaluate(model, X_test, y_test)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Selected", winner)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        train()
