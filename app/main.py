"""FastAPI app: serves the best (champion) model from the MLflow registry."""
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from src.config import FEATURES, MODEL_ALIAS, MODEL_NAME, TRACKING_URI

state = {}  # holds the loaded model while the server runs


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the server starts, not on every request."""
    mlflow.set_tracking_uri(TRACKING_URI)
    # Look up which registered version currently has the @champion alias.
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    state["version"] = str(version.version)
    state["run_id"] = version.run_id
    yield            # the server handles requests here
    state.clear()    # tidy up when the server stops


app = FastAPI(title="House Price Prediction API", version="1.0.0", lifespan=lifespan)


class HouseFeatures(BaseModel):
    """The input: one California housing district.

    FastAPI checks every request against these rules and rejects bad input
    (missing fields, wrong types, impossible values) with a clear error.
    The example below pre-fills the Swagger UI form.
    """
    model_config = ConfigDict(json_schema_extra={"example": {
        "longitude": -121.95, "latitude": 37.35, "housing_median_age": 27,
        "total_rooms": 2875, "total_bedrooms": 540, "population": 1432,
        "households": 515, "median_income": 5.1234,
        "ocean_proximity": "<1H OCEAN",
    }})

    longitude: float = Field(ge=-125, le=-114)   # must be inside California
    latitude: float = Field(ge=32, le=42.5)
    housing_median_age: float = Field(ge=0, le=100)
    total_rooms: float = Field(gt=0)
    total_bedrooms: float = Field(gt=0)
    population: float = Field(gt=0)
    households: float = Field(gt=0)
    median_income: float = Field(gt=0, description="In tens of thousands of dollars")
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


class Prediction(BaseModel):
    """The output: the predicted price and which model made it."""
    # Pydantic normally reserves names starting with "model_"; allow them here.
    model_config = ConfigDict(protected_namespaces=())

    predicted_price_usd: float
    model_name: str
    model_version: str
    mlflow_run_id: str


@app.get("/health")
def health():
    """Quick check that the server is up and which model it loaded."""
    return {"status": "ok", "model_version": state["version"]}


@app.post("/predict", response_model=Prediction)
def predict(house: HouseFeatures):
    """Predict the median house value for one district."""
    # Turn the request into a one-row table with columns in training order.
    row = pd.DataFrame([house.model_dump()])[FEATURES]
    return Prediction(
        predicted_price_usd=round(float(state["model"].predict(row)[0]), 2),
        model_name=MODEL_NAME,
        model_version=state["version"],
        mlflow_run_id=state["run_id"],
    )
