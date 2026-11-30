"""
Model training and serialization script for Airbnb Price Prediction.

Model: HistGradientBoostingRegressor trained on log1p(price), predicting in USD.

All data loading, currency normalisation, low-price outlier removal and feature
engineering live in src/preprocessing/pipeline.py. This script only splits, fits,
evaluates and saves.
"""
import os
import json
import joblib
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.compose import TransformedTargetRegressor

from src.preprocessing.pipeline import (
    build_model_pipeline,
    prepare_training_data,
    FEATURE_COLS,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
    AMENITY_FLAG_COLS,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "listings_clean.csv"
REMOVED_DATA_PATH = BASE_DIR / "data" / "processed" / "listings_price_outliers.csv"
MODEL_DIR = BASE_DIR / "src" / "models"
MODEL_FILE = MODEL_DIR / "model.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"

BASE_CURRENCY = "USD"
USE_LIVE_FX = os.getenv("USE_LIVE_FX", "1") == "1"   # falls back to static rates if the fetch fails
RANDOM_STATE = 42


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R2_Score": round(float(r2_score(y_true, y_pred)), 4),
        # error in log space = relative error; this is what the model actually optimises
        "RMSLE": round(float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))), 4),
        "MedAPE_pct": round(float(np.median(np.abs(y_pred - y_true) / y_true) * 100), 2),
    }


def train_and_save_model() -> Tuple[TransformedTargetRegressor, Dict[str, Any]]:
    """Trains regression model, computes evaluation metrics, and serializes artifact."""
    df, removed = prepare_training_data(
        RAW_DATA_DIR, base_currency=BASE_CURRENCY, use_live_fx=USE_LIVE_FX
    )

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    removed.to_csv(REMOVED_DATA_PATH, index=False)   # audit trail: eyeball these before trusting the filter
    print(f"[+] Clean dataset saved to {PROCESSED_DATA_PATH} ({len(df)} records)")
    print(f"[+] Removed {len(removed)} too-low prices -> {REMOVED_DATA_PATH}")
    if len(removed):
        print("    by reason:", removed["outlier_reason"].value_counts().to_dict())
        print("    by city:  ", removed["city"].value_counts().to_dict())

    X = df[FEATURE_COLS]
    y = df["price"]
    city = df["city"]

    # Stratify on city so every market is represented in both folds
    stratify = city if city.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test, city_train, city_test = train_test_split(
        X, y, city, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )

    print("[+] Building pipeline and fitting model (HistGradientBoostingRegressor on log1p(price))...")
    regressor = HistGradientBoostingRegressor(
        loss="squared_error",        # on log1p(price) this minimises squared LOG error
        learning_rate=0.06,
        max_iter=800,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,         # holds out 10% of the TRAIN fold internally; test set is never touched
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=RANDOM_STATE,
    )
    model = build_model_pipeline(regressor)
    model.fit(X_train, y_train)

    n_iter_used = int(model.regressor_.named_steps["model"].n_iter_)

    # Evaluate (predict() already returns USD, the log transform is inverted inside the model)
    y_pred = model.predict(X_test)
    overall = _regression_metrics(y_test, y_pred)

    # Naive baseline: predict each city's median training price. The model has to beat this
    # by a wide margin or it has only learned "which city is this".
    city_median = y_train.groupby(city_train).median()
    baseline_pred = city_test.map(city_median).fillna(y_train.median()).to_numpy()
    baseline = _regression_metrics(y_test, baseline_pred)

    per_city = {}
    for c in sorted(city_test.unique()):
        m = (city_test == c).to_numpy()
        per_city[c] = {"n_test": int(m.sum()), **_regression_metrics(y_test[m], y_pred[m])}

    metrics = {
        "model_type": "HistGradientBoostingRegressor",
        "target_transform": "log1p",
        "currency": BASE_CURRENCY,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "n_low_price_outliers_removed": int(len(removed)),
        "n_boosting_iterations": n_iter_used,
        "metrics": overall,
        "baseline_city_median": baseline,
        "per_city": per_city,
        "features": {
            "numerical": NUMERICAL_COLS,
            "categorical": CATEGORICAL_COLS,
            "amenity_flags": AMENITY_FLAG_COLS,
        },
    }

    print("\n--- Model Evaluation Results (test set, USD) ---")
    print(f"MAE:        ${overall['MAE']:.2f}   (city-median baseline: ${baseline['MAE']:.2f})")
    print(f"RMSE:       ${overall['RMSE']:.2f}   (baseline: ${baseline['RMSE']:.2f})")
    print(f"R² Score:   {overall['R2_Score']:.4f}   (baseline: {baseline['R2_Score']:.4f})")
    print(f"RMSLE:      {overall['RMSLE']:.4f}   (baseline: {baseline['RMSLE']:.4f})")
    print(f"MedAPE:     {overall['MedAPE_pct']:.1f}%   (baseline: {baseline['MedAPE_pct']:.1f}%)")
    print(f"Boosting iterations used (early stopping): {n_iter_used}")
    print("Per city:")
    for c, m in per_city.items():
        print(f"  {c:<12} n={m['n_test']:<5} MAE=${m['MAE']:<8} MedAPE={m['MedAPE_pct']}%  R2={m['R2_Score']}")
    print("------------------------------------------------\n")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"[+] Serialized model saved to {MODEL_FILE}")

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[+] Model metrics saved to {METRICS_FILE}")

    return model, metrics


if __name__ == "__main__":
    train_and_save_model()