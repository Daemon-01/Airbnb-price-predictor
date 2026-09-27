"""
Integration tests for FastAPI endpoints.
"""
from fastapi.testclient import TestClient
from api.main import app, load_ml_model

# Ensure model is initialized for tests
load_ml_model()
client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "Airbnb Price Prediction Service" in data["message"]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_model_info_endpoint():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "RandomForest" in data["model_type"]
    assert "metrics" in data


def test_predict_single_listing():
    payload = {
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
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert data["predicted_price"] > 0
    assert data["price_range_low"] <= data["predicted_price"]
    assert data["price_range_high"] >= data["predicted_price"]
    assert data["currency"] == "USD"


def test_predict_batch_listings():
    payload = {
        "listings": [
            {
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
            },
            {
                "neighbourhood_group": "Brooklyn",
                "room_type": "Private room",
                "latitude": 40.6782,
                "longitude": -73.9442,
                "accommodates": 2,
                "bedrooms": 1,
                "bathrooms": 1.0,
                "minimum_nights": 1,
                "number_of_reviews": 12,
                "reviews_per_month": 1.0,
                "calculated_host_listings_count": 1,
                "availability_365": 100,
            },
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_listings"] == 2
    assert len(data["predictions"]) == 2
    assert data["mean_predicted_price"] > 0
