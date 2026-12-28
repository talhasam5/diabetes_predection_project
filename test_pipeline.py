import json
import unittest
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.predict import predict


class PipelineTests(unittest.TestCase):
    def test_missing_features(self):
        with self.assertRaisesRegex(ValueError, "Missing features"):
            predict(pd.DataFrame({"age": [50]}))

    def test_saved_model(self):
        frame = pd.read_csv("artifacts/test.csv")
        labels = frame.pop("diabetes")
        result = predict(frame)
        self.assertTrue(result.score.between(0, 1).all())
        report = json.loads(Path("artifacts/metrics.json").read_text())
        self.assertEqual(confusion_matrix(labels, result.prediction).tolist(),
                         report["hist_gradient_boosting"]["confusion_matrix"])

    def test_split(self):
        train = pd.read_csv("artifacts/train.csv")
        test = pd.read_csv("artifacts/test.csv")
        self.assertTrue(train.merge(test, on=list(train.columns)).empty)
