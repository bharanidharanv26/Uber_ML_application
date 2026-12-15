import os
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

import pandas as pd
import joblib
from dotenv import load_dotenv


# --------------------------------------------------
# 1. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(title="Uber ML Prediction API")

# Routes are registered twice: at the root for local development, and under
# /api because Vercel forwards the original /api/... path to the backend.
api = APIRouter()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 2. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from .env")


# --------------------------------------------------
# 3. CONNECT TO POSTGRESQL
# --------------------------------------------------

engine = create_engine(DATABASE_URL, pool_pre_ping=True)

try:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    print("PostgreSQL connected successfully!")

except Exception as e:
    raise RuntimeError(f"PostgreSQL connection failed: {e}")


# --------------------------------------------------
# 4. LOAD TRAINED ML MODELS
# --------------------------------------------------

# Use the compressed deployment copy when it exists. It contains the same
# trained models and only takes less space. The original file is untouched.
compressed_model_path = BASE_DIR / "uber_models_compressed.joblib"
model_path = (
    compressed_model_path
    if compressed_model_path.exists()
    else BASE_DIR / "uber_models.joblib"
)

model_data = joblib.load(model_path)

reg_model = model_data["reg_model"]
scaler_reg = model_data["scaler_reg"]

clf_model = model_data["clf_model"]
scaler_clf = model_data["scaler_clf"]
clf_columns = model_data["clf_columns"]

kmeans = model_data["kmeans"]
cluster_scaler = model_data["cluster_scaler"]


# Values used by the one-hot encoding during training.
CITY_OPTIONS = sorted(
    column.replace("city_", "", 1)
    for column in clf_columns
    if column.startswith("city_")
)

PAYMENT_OPTIONS = sorted(
    column.replace("payment_method_", "", 1)
    for column in clf_columns
    if column.startswith("payment_method_")
)


# --------------------------------------------------
# 5. STORE MODEL INPUTS / OUTPUTS IN HISTORY
# --------------------------------------------------

with engine.begin() as connection:
    connection.execute(text("""
        CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY,
            distance_km DOUBLE PRECISION,
            trip_duration DOUBLE PRECISION,
            pickup_hour INTEGER,
            city VARCHAR(100),
            payment_method VARCHAR(50),
            predicted_fare DOUBLE PRECISION,
            predicted_status VARCHAR(50),
            predicted_cluster INTEGER,
            created_at TIMESTAMP DEFAULT now()
        )
    """))
    connection.execute(text(
        "ALTER TABLE predictions "
        "ADD COLUMN IF NOT EXISTS model_type VARCHAR(30) "
        "DEFAULT 'combined'"
    ))
    connection.execute(text(
        "ALTER TABLE predictions "
        "ADD COLUMN IF NOT EXISTS features JSONB"
    ))


# --------------------------------------------------
# 6. INPUT DATA STRUCTURES
# --------------------------------------------------

class FareInput(BaseModel):
    distance_km: float = Field(gt=0, le=1000)
    trip_duration: float = Field(gt=0, le=1440)
    pickup_hour: int = Field(ge=0, le=23)
    pickup_lat: float = Field(ge=-90, le=90)
    pickup_lng: float = Field(ge=-180, le=180)
    drop_lat: float = Field(ge=-90, le=90)
    drop_lng: float = Field(ge=-180, le=180)


class StatusInput(FareInput):
    fare_amount: float = Field(ge=0, le=10000)
    city: Literal[tuple(CITY_OPTIONS)]
    payment_method: Literal[tuple(PAYMENT_OPTIONS)]


class ClusterInput(BaseModel):
    distance_km: float = Field(gt=0, le=1000)
    fare_amount: float = Field(ge=0, le=10000)
    trip_duration: float = Field(gt=0, le=1440)


class TripInput(FareInput):
    """Input for the original combined /predict endpoint."""

    city: Literal[tuple(CITY_OPTIONS)]
    payment_method: Literal[tuple(PAYMENT_OPTIONS)]


# --------------------------------------------------
# 7. PREDICTION HELPERS
# --------------------------------------------------

def predict_fare(values: FareInput) -> float:
    reg_input = pd.DataFrame([{
        "distance_km": values.distance_km,
        "trip_duration": values.trip_duration,
        "pickup_hour": values.pickup_hour,
        "pickup_lat": values.pickup_lat,
        "pickup_lng": values.pickup_lng,
        "drop_lat": values.drop_lat,
        "drop_lng": values.drop_lng
    }])

    reg_scaled = scaler_reg.transform(reg_input)

    return float(reg_model.predict(reg_scaled)[0])


def predict_status(values: StatusInput) -> str:
    clf_input = pd.DataFrame([{
        "distance_km": values.distance_km,
        "fare_amount": values.fare_amount,
        "trip_duration": values.trip_duration,
        "pickup_hour": values.pickup_hour,
        "pickup_lat": values.pickup_lat,
        "pickup_lng": values.pickup_lng,
        "drop_lat": values.drop_lat,
        "drop_lng": values.drop_lng,
        "city": values.city,
        "payment_method": values.payment_method
    }])

    clf_input = pd.get_dummies(
        clf_input,
        columns=["city", "payment_method"],
        dtype=int
    )

    clf_input = clf_input.reindex(columns=clf_columns, fill_value=0)

    clf_scaled = scaler_clf.transform(clf_input)

    return str(clf_model.predict(clf_scaled)[0])


def predict_cluster(values: ClusterInput) -> int:
    cluster_input = pd.DataFrame([{
        "distance_km": values.distance_km,
        "fare_amount": values.fare_amount,
        "trip_duration": values.trip_duration
    }])

    cluster_scaled = cluster_scaler.transform(cluster_input)

    return int(kmeans.predict(cluster_scaled)[0])


def save_prediction(model_type: str, features: dict, result: dict) -> int:
    insert_query = text("""
        INSERT INTO predictions (
            distance_km,
            trip_duration,
            pickup_hour,
            city,
            payment_method,
            predicted_fare,
            predicted_status,
            predicted_cluster,
            model_type,
            features
        )
        VALUES (
            :distance_km,
            :trip_duration,
            :pickup_hour,
            :city,
            :payment_method,
            :predicted_fare,
            :predicted_status,
            :predicted_cluster,
            :model_type,
            CAST(:features AS JSONB)
        )
        RETURNING id
    """)

    with engine.begin() as connection:
        row_id = connection.execute(insert_query, {
            "distance_km": features.get("distance_km"),
            "trip_duration": features.get("trip_duration"),
            "pickup_hour": features.get("pickup_hour"),
            "city": features.get("city"),
            "payment_method": features.get("payment_method"),
            "predicted_fare": result.get("predicted_fare"),
            "predicted_status": result.get("predicted_status"),
            "predicted_cluster": result.get("predicted_cluster"),
            "model_type": model_type,
            "features": json.dumps(features)
        }).scalar_one()

    return row_id


# --------------------------------------------------
# 8. HOME + OPTIONS ENDPOINTS
# --------------------------------------------------

@api.get("/")
def home():
    return {
        "message": "Uber ML Prediction API is running",
        "models": ["Regression", "Classification", "Clustering"],
        "database": "Connected"
    }


@api.get("/options")
def options():
    return {
        "cities": CITY_OPTIONS,
        "payment_methods": PAYMENT_OPTIONS,
        "features": {
            "regression": [
                "distance_km",
                "trip_duration",
                "pickup_hour",
                "pickup_lat",
                "pickup_lng",
                "drop_lat",
                "drop_lng"
            ],
            "classification": clf_columns,
            "clustering": ["distance_km", "fare_amount", "trip_duration"]
        }
    }


# --------------------------------------------------
# 9. SEPARATE PREDICTION ENDPOINTS
# --------------------------------------------------

@api.post("/predict/fare")
def predict_fare_endpoint(values: FareInput):
    try:
        predicted_fare = predict_fare(values)

        prediction_id = save_prediction(
            "regression",
            values.model_dump(),
            {"predicted_fare": predicted_fare}
        )

        return {
            "message": "Fare prediction saved successfully",
            "prediction_id": prediction_id,
            "predicted_fare": round(predicted_fare, 2)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api.post("/predict/status")
def predict_status_endpoint(values: StatusInput):
    try:
        predicted_status = predict_status(values)

        prediction_id = save_prediction(
            "classification",
            values.model_dump(),
            {"predicted_status": predicted_status}
        )

        return {
            "message": "Trip status prediction saved successfully",
            "prediction_id": prediction_id,
            "predicted_status": predicted_status
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api.post("/predict/cluster")
def predict_cluster_endpoint(values: ClusterInput):
    try:
        predicted_cluster = predict_cluster(values)

        prediction_id = save_prediction(
            "clustering",
            values.model_dump(),
            {"predicted_cluster": predicted_cluster}
        )

        return {
            "message": "Cluster prediction saved successfully",
            "prediction_id": prediction_id,
            "predicted_cluster": predicted_cluster
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# 10. ORIGINAL COMBINED ENDPOINT
# --------------------------------------------------

@api.post("/predict")
def predict_trip(trip: TripInput):
    try:
        predicted_fare = predict_fare(trip)

        predicted_status = predict_status(StatusInput(
            **trip.model_dump(),
            fare_amount=max(predicted_fare, 0)
        ))

        predicted_cluster = predict_cluster(ClusterInput(
            distance_km=trip.distance_km,
            fare_amount=max(predicted_fare, 0),
            trip_duration=trip.trip_duration
        ))

        prediction_id = save_prediction(
            "combined",
            trip.model_dump(),
            {
                "predicted_fare": predicted_fare,
                "predicted_status": predicted_status,
                "predicted_cluster": predicted_cluster
            }
        )

        return {
            "message": "Prediction completed and saved successfully",
            "prediction_id": prediction_id,
            "predicted_fare": round(predicted_fare, 2),
            "predicted_status": predicted_status,
            "predicted_cluster": predicted_cluster
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# 11. PREDICTION HISTORY
# --------------------------------------------------

@api.get("/predictions")
def prediction_history(limit: int = Query(default=50, ge=1, le=500)):
    try:
        with engine.connect() as connection:
            rows = connection.execute(text("""
                SELECT
                    id,
                    distance_km,
                    trip_duration,
                    pickup_hour,
                    city,
                    payment_method,
                    predicted_fare,
                    predicted_status,
                    predicted_cluster,
                    model_type,
                    features,
                    created_at
                FROM predictions
                ORDER BY id DESC
                LIMIT :limit
            """), {"limit": limit}).mappings().all()

        items = []
        for row in rows:
            item = dict(row)
            if item["created_at"] is not None:
                item["created_at"] = item["created_at"].isoformat()
            if item["predicted_fare"] is not None:
                item["predicted_fare"] = round(item["predicted_fare"], 2)
            items.append(item)

        return {"items": items, "count": len(items)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# 12. REGISTER ROUTES
# --------------------------------------------------

app.include_router(api)
app.include_router(api, prefix="/api", include_in_schema=False)
