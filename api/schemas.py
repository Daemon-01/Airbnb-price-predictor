"""
Pydantic data validation schemas for Airbnb Price Prediction API.
"""
from datetime import datetime, timezone
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict



NeighbourhoodGroupType = Literal[
    "Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"
]

RoomType = Literal[
    "Entire home/apt", "Private room", "Shared room", "Hotel room"
]


class ListingInput(BaseModel):
    """Schema for a single Airbnb listing features input."""
    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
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
        }
    )

    neighbourhood_group: str = Field(
        default="Manhattan",
        description="Borough / area where the property is located"
    )
    room_type: str = Field(
        default="Entire home/apt",
        description="Type of space offered"
    )
    latitude: float = Field(
        default=40.7831,
        description="Listing geographic latitude"
    )
    longitude: float = Field(
        default=-73.9712,
        description="Listing geographic longitude"
    )
    accommodates: int = Field(
        default=2,
        ge=1,
        le=30,
        description="Maximum guest capacity"
    )
    bedrooms: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Number of bedrooms"
    )
    bathrooms: float = Field(
        default=1.0,
        ge=0.5,
        le=15.0,
        description="Number of bathrooms"
    )
    minimum_nights: int = Field(
        default=2,
        ge=1,
        le=365,
        description="Minimum number of booking nights"
    )
    number_of_reviews: int = Field(
        default=10,
        ge=0,
        le=2000,
        description="Total lifetime reviews received"
    )
    reviews_per_month: float = Field(
        default=1.0,
        ge=0.0,
        le=100.0,
        description="Average review frequency per month"
    )
    calculated_host_listings_count: int = Field(
        default=1,
        ge=1,
        le=500,
        description="Number of properties managed by the host"
    )
    availability_365: int = Field(
        default=180,
        ge=0,
        le=365,
        description="Number of days listing is available within 365 days"
    )


class ListingPrediction(BaseModel):
    """Schema for individual prediction output."""
    predicted_price: float = Field(..., description="Estimated nightly price in USD")
    price_range_low: float = Field(..., description="Estimated lower bound (90% confidence)")
    price_range_high: float = Field(..., description="Estimated upper bound (90% confidence)")
    currency: str = Field(default="USD", description="Currency symbol/code")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BatchListingInput(BaseModel):
    """Schema for batch prediction requests."""
    listings: List[ListingInput] = Field(..., description="List of listings to predict")


class BatchListingPrediction(BaseModel):
    """Schema for batch prediction response."""
    predictions: List[ListingPrediction]
    total_listings: int
    mean_predicted_price: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class HealthResponse(BaseModel):
    """Schema for healthcheck status."""
    status: str
    model_loaded: bool
    version: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ModelInfoResponse(BaseModel):
    """Schema for model inspection endpoint."""
    model_config = ConfigDict(extra="allow")
    model_type: str
    target_transform: Optional[str] = None
    currency: Optional[str] = "USD"
    training_date: Optional[str] = None
    n_train_samples: Optional[int] = None
    n_test_samples: Optional[int] = None
    n_low_price_outliers_removed: Optional[int] = None
    n_boosting_iterations: Optional[int] = None
    metrics: dict = Field(default_factory=dict)
    baseline_city_median: Optional[dict] = None
    per_city: Optional[dict] = None
    features: dict = Field(default_factory=dict)
