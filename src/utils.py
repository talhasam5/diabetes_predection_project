import os
import pickle
from typing import Dict, Any

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    classification_report
)

from src.exception import CustomException
from src.logger import get_logger

logger = get_logger(__name__)


def save_object(file_path: str, obj: Any) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logger.info(f"Object saved successfully at: {file_path}")
    except Exception as e:
        raise CustomException(e)


def load_object(file_path: str) -> Any:
    try:
        logger.info(f"Loading object from: {file_path}")
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise CustomException(e)


def evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    models: Dict,
    params: Dict
) -> Dict:
    try:
        report = {}
        logger.info("Model evaluation started")

        for model_name, model in models.items():
            logger.info(f"Training model: {model_name}")

            param_grid = params.get(model_name, {})

            gs = GridSearchCV(
                model,
                param_grid,
                cv=3,
                n_jobs=-1,
                scoring="f1"  # classification ke liye f1 use karo
            )
            gs.fit(X_train, y_train)
            best_model = gs.best_estimator_

            y_test_pred = best_model.predict(X_test)
            y_test_proba = (
                best_model.predict_proba(X_test)[:, 1]
                if hasattr(best_model, "predict_proba")
                else None
            )

            report[model_name] = {
                "f1_score": f1_score(y_test, y_test_pred),
                "recall": recall_score(y_test, y_test_pred),
                "precision": precision_score(y_test, y_test_pred),
                "roc_auc": roc_auc_score(y_test, y_test_proba) if y_test_proba is not None else None,
                "best_params": gs.best_params_,
                "classification_report": classification_report(y_test, y_test_pred)
            }

            logger.info(
                f"{model_name} — F1: {report[model_name]['f1_score']:.4f}, "
                f"Recall: {report[model_name]['recall']:.4f}, "
                f"ROC-AUC: {report[model_name]['roc_auc']:.4f}"
            )

        logger.info("Model evaluation completed")
        return report

    except Exception as e:
        raise CustomException(e)