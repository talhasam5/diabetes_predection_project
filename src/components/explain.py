"""Export global feature importance for the selected tree model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.components.data_transformation import FEATURES

OUT = Path("artifacts")


def explain():
    pipeline = joblib.load(OUT / "diabetes.joblib")
    sample = pd.read_csv(OUT / "test.csv").sample(500, random_state=42)
    transform, tree = pipeline.steps[0][1], pipeline.steps[1][1]
    values = shap.TreeExplainer(tree)(transform.transform(sample[FEATURES])).values
    if values.ndim == 3:
        values = values[:, :, 1]
    names = [s.split("__", 1)[1] for s in transform.get_feature_names_out()]
    groups = {}
    for feature in FEATURES:
        positions = [i for i, name in enumerate(names)
                     if name == feature or name.startswith(feature + "_")]
        assert positions
        groups[feature] = float(np.abs(values[:, positions].sum(axis=1)).mean())
    ranked = dict(sorted(groups.items(), key=lambda kv: -kv[1]))
    (OUT / "importance.json").write_text(json.dumps(ranked, indent=2) + "\n")
    print(ranked)


if __name__ == "__main__":
    explain()
