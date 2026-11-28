"""FastAPI REST API exposing the trained model.

Run locally:  uvicorn app.api:app --reload
Docs:         http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.inference import get_model_path, load_model, predict_one

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup instead of on every request.
    state["model"] = load_model()
    yield
    state["model"] = None


app = FastAPI(
    title="ML Classifier API",
    description="Serves the Logistic Regression model trained in Assignment 1.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    x1: float
    x2: float

    model_config = {"json_schema_extra": {"examples": [{"x1": 0.5, "x2": 1.2}]}}


class PredictResponse(BaseModel):
    prediction: int
    probability: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_path": str(get_model_path()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not available. Train the model first.")
    return predict_one(state["model"], request.x1, request.x2)
