import os
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("artifacts", "data.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    source_data_path: str = os.path.join("notebook", "data", "diabetes_prediction_dataset.csv")


class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logger.info("Data ingestion process started")
        try:
            df = pd.read_csv(self.ingestion_config.source_data_path)
            logger.info(f"Raw dataset loaded. Shape: {df.shape}")

            required_columns = [
                "age", "gender", "diabetes", "bmi",
                "HbA1c_level", "blood_glucose_level",
                "hypertension", "heart_disease", "smoking_history"
            ]
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise CustomException(
                    ValueError(f"Missing expected columns: {missing_columns}")
                )

            # EDA Finding 1: age < 2 remove (infant rows, zero variance)
            before = df.shape[0]
            df = df[df["age"] >= 2]
            logger.info(f"Removed age < 2 rows: {before - df.shape[0]} dropped")

            # EDA Finding 2: duplicates remove (train-test contamination risk)
            before = df.shape[0]
            df = df.drop_duplicates()
            logger.info(f"Removed duplicates: {before - df.shape[0]} dropped")

            # EDA Finding 3: gender Other remove (18 rows, statistically unusable)
            before = df.shape[0]
            df = df[df["gender"] != "Other"]
            logger.info(f"Removed gender==Other: {before - df.shape[0]} dropped")

            if df.empty:
                raise CustomException(
                    ValueError("Dataset empty after cleaning — check filter logic")
                )

            logger.info(f"Dataset shape after cleaning: {df.shape}")

            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logger.info(f"Cleaned data saved to {self.ingestion_config.raw_data_path}")

            # EDA Finding 4: stratified split (class imbalance 91.5/8.5)
            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["diabetes"]
            )

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logger.info(
                f"Diabetes ratio — train: {train_set['diabetes'].mean():.4f}, "
                f"test: {test_set['diabetes'].mean():.4f}"
            )
            logger.info(f"Train shape: {train_set.shape}, Test shape: {test_set.shape}")
            logger.info("Data ingestion completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e)


if __name__ == "__main__":
    obj = DataIngestion()
    train_path, test_path = obj.initiate_data_ingestion()
    print(f"Train: {train_path}")
    print(f"Test: {test_path}")