"""Score a CSV using the trusted local pipeline."""
import argparse

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.components.data_transformation import FEATURES


def predict(frame):
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing features: {missing}")
    model = joblib.load("artifacts/diabetes.joblib")
    with threadpool_limits(limits=1):
        X = frame[FEATURES]
        return pd.DataFrame({"prediction": model.predict(X),
                             "score": model.predict_proba(X)[:, 1]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    args = parser.parse_args()
    print(predict(pd.read_csv(args.csv)).to_csv(index=False), end="")
