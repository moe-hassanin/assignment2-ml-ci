"""Model loading and single-sample inference used by the REST API."""
import os
from pathlib import Path

import joblib
import pandas as pd

from app.train import FEATURES

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model_A.joblib"


def get_model_path() -> Path:
    """Model location; can be overridden with the MODEL_PATH environment variable."""
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_model(model_path=None):
    """Return the trained model, or None if no model file exists yet."""
    path = Path(model_path) if model_path else get_model_path()
    if not path.exists():
        return None
    return joblib.load(path)


def predict_one(model, x1: float, x2: float) -> dict:
    """Predict the label and class-1 probability for one (x1, x2) sample."""
    X = pd.DataFrame([[x1, x2]], columns=FEATURES)
    label = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])
    return {"prediction": label, "probability": probability}
