"""
FastAPI application for Airbnb Price Prediction Service.
"""
import os
import json
import joblib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ListingInput,
    ListingPrediction,
    BatchListingInput,
    BatchListingPrediction,
    HealthResponse,
    ModelInfoResponse,
)
from src.training.train import train_and_save_model, MODEL_FILE, METRICS_FILE

# Global storage for loaded pipeline model and metrics
ml_state: Dict[str, Any] = {
    "pipeline": None,
    "metrics": {},
    "error": None,
}


def load_ml_model():
    """Loads existing model from disk or triggers a training run."""
    try:
        if not MODEL_FILE.exists():
            print("[!] Model file not found. Running training step...")
            pipeline, metrics = train_and_save_model()
            ml_state["pipeline"] = pipeline
            ml_state["metrics"] = metrics
        else:
            print(f"[+] Loading model from {MODEL_FILE}")
            ml_state["pipeline"] = joblib.load(MODEL_FILE)
            if METRICS_FILE.exists():
                with open(METRICS_FILE, "r", encoding="utf-8") as f:
                    ml_state["metrics"] = json.load(f)
            else:
                ml_state["metrics"] = {"status": "Metrics file not found"}
        print("[+] Model loaded successfully.")
    except Exception as e:
        print(f"[-] Error loading model: {e}")
        ml_state["error"] = str(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    load_ml_model()
    yield
    print("[+] Shutting down Price Prediction API")


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="Production-ready REST API for estimating Airbnb nightly listing prices using machine learning.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local Streamlit frontend and client apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def read_root():
    """Root welcoming endpoint."""
    return {
        "message": "Airbnb Price Prediction Service is running",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Healthcheck endpoint reporting model readiness."""
    model_loaded = ml_state["pipeline"] is not None
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0",
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info():
    """Returns metadata and evaluation metrics for the active model."""
    if ml_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    metrics_data = ml_state.get("metrics", {})
    return ModelInfoResponse(
        model_type=metrics_data.get("model_type", "RandomForestRegressor"),
        training_date=metrics_data.get("training_date"),
        metrics=metrics_data.get("metrics", {}),
        features=metrics_data.get("features", {}),
    )


def compute_prediction_bounds(predicted_val: float, error_margin_pct: float = 0.12) -> tuple:
    """Computes realistic price confidence bounds."""
    low = max(10.0, round(predicted_val * (1 - error_margin_pct), 2))
    high = round(predicted_val * (1 + error_margin_pct), 2)
    return low, high


@app.post("/predict", response_model=ListingPrediction, tags=["Prediction"])
def predict_price(listing: ListingInput):
    """Predict the nightly price for a single Airbnb listing."""
    if ml_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    try:
        input_dict = listing.model_dump()
        input_df = pd.DataFrame([input_dict])

        pred_val = float(ml_state["pipeline"].predict(input_df)[0])
        pred_val = round(max(10.0, pred_val), 2)
        low, high = compute_prediction_bounds(pred_val)

        return ListingPrediction(
            predicted_price=pred_val,
            price_range_low=low,
            price_range_high=high,
            currency="USD",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Inference error: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchListingPrediction, tags=["Prediction"])
def predict_price_batch(batch_input: BatchListingInput):
    """Predict prices for a batch of Airbnb listings."""
    if ml_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    if not batch_input.listings:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Listing batch list cannot be empty."
        )

    try:
        rows = [item.model_dump() for item in batch_input.listings]
        input_df = pd.DataFrame(rows)

        predictions_raw = ml_state["pipeline"].predict(input_df)

        prediction_items = []
        for raw_p in predictions_raw:
            p_val = round(max(10.0, float(raw_p)), 2)
            low, high = compute_prediction_bounds(p_val)
            prediction_items.append(
                ListingPrediction(
                    predicted_price=p_val,
                    price_range_low=low,
                    price_range_high=high,
                    currency="USD",
                )
            )

        mean_price = round(float(np.mean([p.predicted_price for p in prediction_items])), 2)

        return BatchListingPrediction(
            predictions=prediction_items,
            total_listings=len(prediction_items),
            mean_predicted_price=mean_price,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch inference error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
