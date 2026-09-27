# 🏠 Airbnb Price Prediction Service

A production-ready machine learning service for real estate valuation and Airbnb nightly price prediction. Built with **Scikit-Learn**, **FastAPI**, and **Streamlit**.

---

## 📁 Project Structure

```text
Airbnb/
├── data/               # Store your raw and processed datasets
│   ├── raw/            # Original, immutable datasets
│   └── processed/      # Cleaned data ready for training
├── notebooks/          # For EDA and model experimentation
│   └── eda_and_experimentation.ipynb
├── src/                # The "business logic" (reusable code)
│   ├── __init__.py
│   ├── preprocessing/  # Scripts to clean data and create features
│   │   ├── __init__.py
│   │   └── pipeline.py
│   ├── training/       # Scripts to train the model
│   │   ├── __init__.py
│   │   └── train.py
│   └── models/         # Serialized model files (.joblib)
├── api/                # The backend (FastAPI)
│   ├── __init__.py
│   ├── main.py         # The app and endpoints
│   └── schemas.py      # Pydantic models for validation
├── app/                # The frontend (Streamlit)
│   ├── __init__.py
│   └── ui.py           # The UI dashboard
├── tests/              # Unit and integration tests
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
├── Dockerfile          # Container configuration
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

---

## 🚀 Quick Start

### 1. Environment Setup

Clone and install dependencies inside a virtual environment:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

---

### 2. Train the Model

To generate the dataset (if raw data is not provided) and train the regression pipeline:

```bash
python -m src.training.train
```

Outputs will be saved in:
- `data/raw/listings.csv`
- `data/processed/listings_clean.csv`
- `src/models/model.joblib`
- `src/models/metrics.json`

---

### 3. Run Backend API (FastAPI)

Start the high-performance asynchronous REST API:

```bash
uvicorn api.main:app --reload --port 8000
```

- **Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)
- **Model Info & Metrics**: [http://localhost:8000/model/info](http://localhost:8000/model/info)

---

### 4. Run Frontend Dashboard (Streamlit)

Start the interactive web dashboard:

```bash
streamlit run app/ui.py
```

Dashboard will open in your browser at [http://localhost:8501](http://localhost:8501).

---

## 📡 API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Healthcheck and model readiness check |
| `GET` | `/model/info` | Live metadata, evaluation metrics, and feature names |
| `POST` | `/predict` | Single listing price prediction + 90% confidence interval |
| `POST` | `/predict/batch` | High-throughput batch predictions from list or CSV upload |

### Example Request (`POST /predict`):

```json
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
  "availability_365": 220
}
```

### Example Response:

```json
{
  "predicted_price": 248.50,
  "price_range_low": 218.68,
  "price_range_high": 278.32,
  "currency": "USD",
  "timestamp": "2026-09-22T09:45:00.000000"
}
```

---

## 🧪 Running Tests

Execute the automated test suite with pytest:

```bash
pytest tests/ -v
```

---

## 🐳 Docker Deployment

Build and run using Docker:

```bash
# Build Docker image
docker build -t airbnb-price-service .

# Run FastAPI backend container
docker run -d -p 8000:8000 --name airbnb-api airbnb-price-service

# Run Streamlit frontend container
docker run -d -p 8501:8501 --name airbnb-ui -e API_URL=http://host.docker.internal:8000 airbnb-price-service streamlit run app/ui.py
```
