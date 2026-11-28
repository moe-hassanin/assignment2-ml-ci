"""Evaluate a trained model on a labelled CSV dataset (from Assignment 1)."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from app.train import FEATURES, TARGET


def evaluate_model(model_path, data_csv, metrics_path):
    """Load a model, predict on the dataset and write accuracy / F1 as JSON."""
    model = joblib.load(model_path)
    df = pd.read_csv(data_csv)

    predictions = model.predict(df[FEATURES])
    metrics = {
        "dataset": Path(data_csv).name,
        "n_samples": int(len(df)),
        "accuracy": float(accuracy_score(df[TARGET], predictions)),
        "f1": float(f1_score(df[TARGET], predictions)),
    }

    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()

    metrics = evaluate_model(args.model, args.data, args.metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
