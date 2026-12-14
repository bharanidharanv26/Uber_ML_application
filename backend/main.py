
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text


# --------------------------------------------------
# 1. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(title="Uber ML Prediction API")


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

model_data = joblib.load(BASE_DIR / "uber_models.joblib")

reg_model = model_data["reg_model"]
scaler_reg = model_data["scaler_reg"]

clf_model = model_data["clf_model"]
scaler_clf = model_data["scaler_clf"]
clf_columns = model_data["clf_columns"]

kmeans = model_data["kmeans"]
cluster_scaler = model_data["cluster_scaler"]

print("All ML models loaded successfully!")


# --------------------------------------------------
# 5. INPUT DATA STRUCTURE
# --------------------------------------------------

class TripInput(BaseModel):

    distance_km: float = Field(gt=0)
    trip_duration: float = Field(gt=0)
    pickup_hour: int = Field(ge=0, le=23)

    pickup_lat: float
    pickup_lng: float

    drop_lat: float
    drop_lng: float

    city: str
    payment_method: str


# --------------------------------------------------
# 6. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Uber ML Prediction API is running",
        "models": [
            "Regression",
            "Classification",
            "Clustering"
        ],
        "database": "Connected"
    }


# --------------------------------------------------
# 7. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_trip(trip: TripInput):

    try:

        # ------------------------------------------
        # A. REGRESSION - PREDICT FARE
        # ------------------------------------------

        reg_input = pd.DataFrame([{
            "distance_km": trip.distance_km,
            "trip_duration": trip.trip_duration,
            "pickup_hour": trip.pickup_hour,
            "pickup_lat": trip.pickup_lat,
            "pickup_lng": trip.pickup_lng,
            "drop_lat": trip.drop_lat,
            "drop_lng": trip.drop_lng
        }])

        reg_scaled = scaler_reg.transform(reg_input)

        predicted_fare = float(
            reg_model.predict(reg_scaled)[0]
        )


        # ------------------------------------------
        # B. CLASSIFICATION - PREDICT TRIP STATUS
        # ------------------------------------------

        clf_input = pd.DataFrame([{
            "distance_km": trip.distance_km,
            "fare_amount": predicted_fare,
            "trip_duration": trip.trip_duration,
            "pickup_hour": trip.pickup_hour,
            "pickup_lat": trip.pickup_lat,
            "pickup_lng": trip.pickup_lng,
            "drop_lat": trip.drop_lat,
            "drop_lng": trip.drop_lng,
            "city": trip.city,
            "payment_method": trip.payment_method
        }])

        clf_input = pd.get_dummies(
            clf_input,
            columns=["city", "payment_method"],
            dtype=int
        )

        clf_input = clf_input.reindex(
            columns=clf_columns,
            fill_value=0
        )

        clf_scaled = scaler_clf.transform(clf_input)

        predicted_status = str(
            clf_model.predict(clf_scaled)[0]
        )


        # ------------------------------------------
        # C. CLUSTERING - PREDICT TRIP GROUP
        # ------------------------------------------

        cluster_input = pd.DataFrame([{
            "distance_km": trip.distance_km,
            "fare_amount": predicted_fare,
            "trip_duration": trip.trip_duration
        }])

        cluster_scaled = cluster_scaler.transform(
            cluster_input
        )

        predicted_cluster = int(
            kmeans.predict(cluster_scaled)[0]
        )


        # ------------------------------------------
        # D. SAVE PREDICTION TO POSTGRESQL
        # ------------------------------------------

        insert_query = text("""
            INSERT INTO predictions (
                distance_km,
                trip_duration,
                pickup_hour,
                city,
                payment_method,
                predicted_fare,
                predicted_status,
                predicted_cluster
            )
            VALUES (
                :distance_km,
                :trip_duration,
                :pickup_hour,
                :city,
                :payment_method,
                :predicted_fare,
                :predicted_status,
                :predicted_cluster
            )
            RETURNING id
        """)

        with engine.begin() as connection:

            result = connection.execute(
                insert_query,
                {
                    "distance_km": trip.distance_km,
                    "trip_duration": trip.trip_duration,
                    "pickup_hour": trip.pickup_hour,
                    "city": trip.city,
                    "payment_method": trip.payment_method,
                    "predicted_fare": predicted_fare,
                    "predicted_status": predicted_status,
                    "predicted_cluster": predicted_cluster
                }
            )

            prediction_id = result.scalar_one()


        # ------------------------------------------
        # E. RETURN RESPONSE
        # ------------------------------------------

        return {
            "message": "Prediction completed and saved successfully",
            "prediction_id": prediction_id,
            "predicted_fare": round(predicted_fare, 2),
            "predicted_status": predicted_status,
            "predicted_cluster": predicted_cluster
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
