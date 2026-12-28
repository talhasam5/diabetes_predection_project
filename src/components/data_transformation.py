"""Build an unfitted feature transformer for the diabetes dataset."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "diabetes"
NUMERIC = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
BINARY = ["hypertension", "heart_disease"]
CATEGORICAL = ["gender", "smoking_history"]
FEATURES = NUMERIC + BINARY + CATEGORICAL


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("flags", "passthrough", BINARY),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
    ])
