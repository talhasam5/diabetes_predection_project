"""Evaluation on a fixed binary classification split."""
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


def evaluate(model, X, y):
    labels = model.predict(X)
    scores = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, labels),
        "precision": precision_score(y, labels, zero_division=0),
        "recall": recall_score(y, labels),
        "f1": f1_score(y, labels),
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "confusion_matrix": confusion_matrix(y, labels, labels=[0, 1]).tolist(),
    }
