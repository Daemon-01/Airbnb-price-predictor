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
NUMERICAL_COLS: list[str] = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "beds",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "review_scores_cleanliness",
]

CATEGORICAL_COLS: list[str] = [
    "neighbourhood_group",
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
]


class ListingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer to add domain-specific Airbnb features, with dynamic city-based imputation."""

    def __init__(self):
        self.city_stats_ = {}
        self.overall_medians_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        # Calculate city-specific centers and median availability
        self.city_stats_ = X.groupby("neighbourhood_group")[["latitude", "longitude"]].median().to_dict('index')
        # Calculate overall median as fallback
        self.overall_medians_ = X[["latitude", "longitude"]].median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Fill missing lat/lon per city (neighbourhood_group)
        for ng, center in self.city_stats_.items():
            mask = (df["neighbourhood_group"] == ng)
            df.loc[mask & df["latitude"].isna(), "latitude"] = center["latitude"]
            df.loc[mask & df["longitude"].isna(), "longitude"] = center["longitude"]

        # Fallback for completely unknown/missing neighbourhood_group
        df["latitude"] = df["latitude"].fillna(self.overall_medians_["latitude"])
        df["longitude"] = df["longitude"].fillna(self.overall_medians_["longitude"])

        # 2. Compute dist_to_center per group (using city-specific median as center)
        df["dist_to_center"] = np.nan
        for ng, center in self.city_stats_.items():
            mask = (df["neighbourhood_group"] == ng)
            df.loc[mask, "dist_to_center"] = np.sqrt(
                (df.loc[mask, "latitude"] - center["latitude"]) ** 2 +
                (df.loc[mask, "longitude"] - center["longitude"]) ** 2
            )
        # Fallback dist_to_center
        df["dist_to_center"] = df["dist_to_center"].fillna(0.0)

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
            df["availability_ratio"] = np.nan  # Will be imputed by pipeline imputer

        # Minimum booking commitment flag
        if "minimum_nights" in df.columns:
            df["is_long_term"] = (df["minimum_nights"] >= 30).astype(int)
        else:
            df["is_long_term"] = 0

        # Amenities count
        if "amenities" in df.columns:
            df["amenities_count"] = df["amenities"].apply(lambda x: len(x.strip("[]").split(",")) if isinstance(x, str) and x.strip("[]") else 0)
        else:
            df["amenities_count"] = 0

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
                NUMERICAL_COLS + ["dist_to_center", "guests_per_bedroom", "availability_ratio", "is_long_term", "amenities_count"],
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
