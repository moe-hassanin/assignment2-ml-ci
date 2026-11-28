"""Train a Logistic Regression model on a CSV dataset (from Assignment 1)."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["x1", "x2"]
TARGET = "label"


def train_model(train_csv, model_path, metrics_path, version="A"):
    """Train the model, save it with joblib and write training metrics as JSON."""
    df = pd.read_csv(train_csv)
    X, y = df[FEATURES], df[TARGET]

    model = LogisticRegression(random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)
    metrics = {
        "model_version": version,
        "n_samples": int(len(df)),
        "accuracy": float(accuracy_score(y, predictions)),
        "f1": float(f1_score(y, predictions)),
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2))
    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    _, metrics = train_model(args.train, args.model, args.metrics, args.version)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
