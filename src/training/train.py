"""
Model training and serialization script for Airbnb Price Prediction.
"""
import os
import json
import joblib
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import (
    build_preprocessor_pipeline,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "listings.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "listings_clean.csv"
MODEL_DIR = BASE_DIR / "src" / "models"
MODEL_FILE = MODEL_DIR / "model.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"


def generate_synthetic_airbnb_data(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Generates realistic synthetic Airbnb listing data."""
    np.random.seed(random_state)

    neighbourhood_groups = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    room_types = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]

    # Probability distributions
    ng_probs = [0.45, 0.35, 0.12, 0.05, 0.03]
    rt_probs = [0.55, 0.40, 0.03, 0.02]

    ng_choice = np.random.choice(neighbourhood_groups, size=n_samples, p=ng_probs)
    rt_choice = np.random.choice(room_types, size=n_samples, p=rt_probs)

    # Coordinates centered around NYC
    lat_center = {"Manhattan": 40.7831, "Brooklyn": 40.6782, "Queens": 40.7282, "Bronx": 40.8448, "Staten Island": 40.5795}
    lon_center = {"Manhattan": -73.9712, "Brooklyn": -73.9442, "Queens": -73.7949, "Bronx": -73.8648, "Staten Island": -74.1502}

    lats = [lat_center[ng] + np.random.normal(0, 0.02) for ng in ng_choice]
    lons = [lon_center[ng] + np.random.normal(0, 0.02) for ng in ng_choice]

    accommodates = np.random.choice([1, 2, 3, 4, 5, 6, 8, 10], size=n_samples, p=[0.15, 0.35, 0.15, 0.20, 0.05, 0.05, 0.03, 0.02])
    bedrooms = np.maximum(1, np.round(accommodates / 2 + np.random.choice([-1, 0, 1], size=n_samples, p=[0.2, 0.7, 0.1]))).astype(int)
    bathrooms = np.maximum(1.0, np.round(bedrooms * 0.75 + np.random.choice([0, 0.5, 1.0], size=n_samples, p=[0.6, 0.3, 0.1]) * 2) / 2)

    minimum_nights = np.random.choice([1, 2, 3, 5, 7, 14, 30], size=n_samples, p=[0.30, 0.30, 0.20, 0.08, 0.05, 0.04, 0.03])
    number_of_reviews = np.random.exponential(scale=25, size=n_samples).astype(int)
    reviews_per_month = np.round(np.clip(number_of_reviews / 12 + np.random.normal(0, 0.5, size=n_samples), 0.05, 12.0), 2)
    calculated_host_listings_count = np.random.choice([1, 2, 3, 4, 8, 15, 30], size=n_samples, p=[0.60, 0.20, 0.08, 0.05, 0.04, 0.02, 0.01])
    availability_365 = np.random.randint(0, 366, size=n_samples)

    # Base price calculation with domain realistic factors
    base_price = 50.0
    ng_multiplier = {"Manhattan": 1.7, "Brooklyn": 1.3, "Queens": 1.0, "Bronx": 0.8, "Staten Island": 0.75}
    rt_multiplier = {"Entire home/apt": 1.6, "Hotel room": 1.5, "Private room": 0.85, "Shared room": 0.45}

    price = []
    for i in range(n_samples):
        p = (
            base_price
            + accommodates[i] * 32.0
            + bedrooms[i] * 45.0
            + bathrooms[i] * 25.0
            + (availability_365[i] / 365.0) * 15.0
            - np.log1p(minimum_nights[i]) * 8.0
        )
        p *= ng_multiplier[ng_choice[i]]
        p *= rt_multiplier[rt_choice[i]]
        # Add realistic noise
        p += np.random.normal(0, p * 0.15)
        p = max(25.0, round(p, 2))
        price.append(p)

    df = pd.DataFrame({
        "neighbourhood_group": ng_choice,
        "room_type": rt_choice,
        "latitude": lats,
        "longitude": lons,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count": calculated_host_listings_count,
        "availability_365": availability_365,
        "price": price,
    })

    return df


def load_or_create_data() -> pd.DataFrame:
    """Loads raw data from disk or creates realistic dataset if not present."""
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    RAW_DATA_DIR = BASE_DIR / "data" / "raw"
    csv_files = list(RAW_DATA_DIR.glob("*.csv"))

    if csv_files:
        print(f"[+] Loading {len(csv_files)} files from {RAW_DATA_DIR}")
        df_list = [pd.read_csv(f, low_memory=False) for f in csv_files]
        df = pd.concat(df_list, ignore_index=True)
    else:
        print("[+] Raw dataset not found. Generating realistic Airbnb training dataset...")
        df = generate_synthetic_airbnb_data(n_samples=3000)
        df.to_csv(RAW_DATA_PATH, index=False)
        print(f"[+] Saved raw dataset to {RAW_DATA_PATH}")

    # Standardize 'price' column if currency formatted string (e.g. '$1,148.24')
    if "price" in df.columns:
        if df["price"].dtype == object or (not df["price"].empty and isinstance(df["price"].dropna().iloc[0], str)):
            df["price"] = (
                df["price"]
                .astype(str)
                .str.replace(r"[\$,]", "", regex=True)
            )
            df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Map neighbourhood group if missing (common in InsideAirbnb raw dumps)
    if "neighbourhood_group" not in df.columns:
        if "neighbourhood_group_cleansed" in df.columns and df["neighbourhood_group_cleansed"].notna().any():
            df["neighbourhood_group"] = df["neighbourhood_group_cleansed"]
        elif "neighbourhood_cleansed" in df.columns and df["neighbourhood_cleansed"].notna().any():
            df["neighbourhood_group"] = df["neighbourhood_cleansed"]
        elif "neighbourhood" in df.columns and df["neighbourhood"].notna().any():
            df["neighbourhood_group"] = df["neighbourhood"]
        else:
            df["neighbourhood_group"] = "Unknown"

    # Extract bathrooms if numeric is missing/null but bathrooms_text exists
    if "bathrooms" in df.columns and df["bathrooms"].isna().any() and "bathrooms_text" in df.columns:
        extracted = df["bathrooms_text"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0].astype(float)
        df["bathrooms"] = df["bathrooms"].fillna(extracted)

    # Basic cleaning / saving processed
    df_clean = df.dropna(subset=["price"]).copy()
    df_clean = df_clean[df_clean["price"] > 0]
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"[+] Clean dataset saved to {PROCESSED_DATA_PATH} ({len(df_clean)} records)")

    return df_clean


def train_and_save_model() -> Tuple[Pipeline, Dict[str, Any]]:
    """Trains regression model, computes evaluation metrics, and serializes artifact."""
    df = load_or_create_data()

    raw_extra_cols = ["amenities"] if "amenities" in df.columns else []
    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS + raw_extra_cols
    X = df[feature_cols]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("[+] Building pipeline and fitting model (RandomForestRegressor)...")
    preprocessor = build_preprocessor_pipeline()
    regressor = RandomForestRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", regressor),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "model_type": "RandomForestRegressor",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "metrics": {
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2_Score": round(r2, 4),
        },
        "features": {
            "numerical": NUMERICAL_COLS,
            "categorical": CATEGORICAL_COLS,
        },
    }

    print("\n--- Model Evaluation Results ---")
    print(f"MAE:      ${mae:.2f}")
    print(f"RMSE:     ${rmse:.2f}")
    print(f"R² Score: {r2:.4f}")
    print("--------------------------------\n")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_FILE)
    print(f"[+] Serialized model saved to {MODEL_FILE}")

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[+] Model metrics saved to {METRICS_FILE}")

    return pipeline, metrics


if __name__ == "__main__":
    train_and_save_model()
