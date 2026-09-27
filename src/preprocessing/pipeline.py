"""
Data preprocessing, feature engineering, and pipeline construction module.
"""
from typing import List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Default expected features
NUMERICAL_COLS: List[str] = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]

CATEGORICAL_COLS: List[str] = [
    "neighbourhood_group",
    "room_type",
]


class ListingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer to add domain-specific Airbnb features."""

    def __init__(self, city_center_lat: float = 40.7128, city_center_lon: float = -74.0060):
        self.city_center_lat = city_center_lat
        self.city_center_lon = city_center_lon

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Handle missing coordinates gracefully with defaults if needed
        lat = df["latitude"] if "latitude" in df.columns else 0.0
        lon = df["longitude"] if "longitude" in df.columns else 0.0

        # Approximate euclidean distance to city center (e.g. NYC / metropolitan center)
        df["dist_to_center"] = np.sqrt(
            (lat - self.city_center_lat) ** 2 + (lon - self.city_center_lon) ** 2
        )

        # Capacity metrics
        if "accommodates" in df.columns and "bedrooms" in df.columns:
            # Add small epsilon to prevent division by zero
            df["guests_per_bedroom"] = df["accommodates"] / (df["bedrooms"].clip(lower=1))
        else:
            df["guests_per_bedroom"] = 1.0

        # Availability ratio in a year (0 to 1)
        if "availability_365" in df.columns:
            df["availability_ratio"] = df["availability_365"] / 365.0
        else:
            df["availability_ratio"] = 0.5

        # Minimum booking commitment flag
        if "minimum_nights" in df.columns:
            df["is_long_term"] = (df["minimum_nights"] >= 30).astype(int)
        else:
            df["is_long_term"] = 0

        return df


def build_preprocessor_pipeline() -> Pipeline:
    """Builds a scikit-learn preprocessing ColumnTransformer pipeline."""
    # Numerical transformation pipeline
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical transformation pipeline
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # Combined preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                NUMERICAL_COLS + ["dist_to_center", "guests_per_bedroom", "availability_ratio", "is_long_term"],
            ),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    # Full preprocessing pipeline including custom feature engineering
    full_pipeline = Pipeline(
        steps=[
            ("engineer", ListingFeatureEngineer()),
            ("preprocessor", preprocessor),
        ]
    )

    return full_pipeline
