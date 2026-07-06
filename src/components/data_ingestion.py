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
    
            if not os.path.exists(self.ingestion_config.source_data_path):
                raise FileNotFoundError(
                    f"Source data not found at: {self.ingestion_config.source_data_path}"
                )

            df = pd.read_csv(self.ingestion_config.source_data_path)
            logger.info(f"Raw dataset loaded. Shape: {df.shape}")

            required_columns = [
                "age", "gender", "diabetes", "bmi",
                "HbA1c_level", "blood_glucose_level",
            ]
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing expected columns in source data: {missing_columns}")

           

            before = df.shape[0]
            df = df[df["age"] >= 2]
            logger.info(f"Removed age < 2 rows: {before - df.shape[0]} dropped (zero-variance, per EDA)")

            before = df.shape[0]
            df = df.drop_duplicates()
            logger.info(f"Removed duplicate rows: {before - df.shape[0]} dropped")

            before = df.shape[0]
            df = df[df["gender"] != "Other"]
            logger.info(f"Removed gender == 'Other' rows: {before - df.shape[0]} dropped (insufficient sample, per EDA)")

            if df.empty:
                raise ValueError("Dataset is empty after cleaning filters — check filter logic")

            logger.info(f"Dataset shape after cleaning: {df.shape}")

            
            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logger.info(f"Cleaned raw data saved to {self.ingestion_config.raw_data_path}")

          
            logger.info("Performing stratified train-test split on 'diabetes' column")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["diabetes"],
            )

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            
            train_ratio = train_set["diabetes"].mean()
            test_ratio = test_set["diabetes"].mean()
            logger.info(
                f"Diabetes positive ratio — train: {train_ratio:.4f}, test: {test_ratio:.4f}"
            )

            logger.info(
                f"Train-test split completed. "
                f"Train shape: {train_set.shape}, Test shape: {test_set.shape}"
            )
            logger.info("Data ingestion process completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            raise CustomException(e)


if __name__ == "__main__":
    obj = DataIngestion()
    train_path, test_path = obj.initiate_data_ingestion()
    print(f"Train data saved at: {train_path}")
    print(f"Test data saved at: {test_path}")