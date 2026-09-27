"""
Unit tests for data preprocessing and feature engineering pipeline.
"""
import pandas as pd
import numpy as np
from src.preprocessing.pipeline import (
    ListingFeatureEngineer,
    build_preprocessor_pipeline,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
)


def test_feature_engineer_transformation():
    sample_df = pd.DataFrame({
        "latitude": [40.7128, 40.7589],
        "longitude": [-74.0060, -73.9851],
        "accommodates": [4, 2],
        "bedrooms": [2, 1],
        "availability_365": [365, 100],
        "minimum_nights": [3, 30],
    })

    engineer = ListingFeatureEngineer()
    engineered_df = engineer.transform(sample_df)

    assert "dist_to_center" in engineered_df.columns
    assert "guests_per_bedroom" in engineered_df.columns
    assert "availability_ratio" in engineered_df.columns
    assert "is_long_term" in engineered_df.columns

    # Check distance at city center is 0
    assert np.isclose(engineered_df.loc[0, "dist_to_center"], 0.0)
    assert engineered_df.loc[0, "guests_per_bedroom"] == 2.0
    assert engineered_df.loc[0, "availability_ratio"] == 1.0
    assert engineered_df.loc[0, "is_long_term"] == 0
    assert engineered_df.loc[1, "is_long_term"] == 1


def test_preprocessor_pipeline_fit_transform():
    pipeline = build_preprocessor_pipeline()

    sample_df = pd.DataFrame({
        "neighbourhood_group": ["Manhattan", "Brooklyn"],
        "room_type": ["Entire home/apt", "Private room"],
        "latitude": [40.7831, 40.6782],
        "longitude": [-73.9712, -73.9442],
        "accommodates": [4, 2],
        "bedrooms": [2, 1],
        "bathrooms": [1.5, 1.0],
        "minimum_nights": [3, 2],
        "number_of_reviews": [45, 10],
        "reviews_per_month": [2.5, 0.8],
        "calculated_host_listings_count": [2, 1],
        "availability_365": [220, 180],
    })

    X_transformed = pipeline.fit_transform(sample_df)

    assert X_transformed is not None
    assert X_transformed.shape[0] == 2
    assert X_transformed.shape[1] > len(NUMERICAL_COLS)
