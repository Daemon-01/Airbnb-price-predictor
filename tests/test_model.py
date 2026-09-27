"""
Tests for model training, synthetic data generation, and prediction serialization.
"""
import pandas as pd
from src.training.train import generate_synthetic_airbnb_data, train_and_save_model


def test_generate_synthetic_data():
    df = generate_synthetic_airbnb_data(n_samples=50, random_state=42)
    assert len(df) == 50
    assert "price" in df.columns
    assert "neighbourhood_group" in df.columns
    assert (df["price"] > 0).all()


def test_model_training_and_serialization(tmp_path, monkeypatch):
    # Train model and verify output pipeline
    pipeline, metrics = train_and_save_model()

    assert pipeline is not None
    assert "metrics" in metrics
    assert "MAE" in metrics["metrics"]
    assert "R2_Score" in metrics["metrics"]
    assert metrics["metrics"]["R2_Score"] > 0.0

    # Test single prediction
    sample_input = pd.DataFrame([{
        "neighbourhood_group": "Manhattan",
        "room_type": "Entire home/apt",
        "latitude": 40.7831,
        "longitude": -73.9712,
        "accommodates": 4,
        "bedrooms": 2,
        "bathrooms": 1.5,
        "minimum_nights": 3,
        "number_of_reviews": 45,
        "reviews_per_month": 2.5,
        "calculated_host_listings_count": 2,
        "availability_365": 220,
    }])

    pred = pipeline.predict(sample_input)
    assert len(pred) == 1
    assert pred[0] > 0
