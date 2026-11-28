import json

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.predict import evaluate_model
from app.train import train_model
from data.generate_data import make_data


@pytest.fixture
def datasets(tmp_path):
    train_csv = tmp_path / "train_A.csv"
    test_csv = tmp_path / "test_A.csv"
    make_data(800, 1, "train_A").to_csv(train_csv, index=False)
    make_data(400, 2, "test_A").to_csv(test_csv, index=False)
    return train_csv, test_csv


# --- Dataset generation -------------------------------------------------------

@pytest.mark.parametrize("kind", ["train_A", "test_A", "test_B", "train_AB", "test_C"])
def test_generated_data_structure(kind):
    df = make_data(200, 7, kind)
    assert list(df.columns) == ["x1", "x2", "label"]
    assert len(df) == 200
    assert df.notna().all().all()
    assert set(df["label"].unique()) <= {0, 1}


def test_data_generation_is_reproducible():
    pd.testing.assert_frame_equal(make_data(100, 1, "train_A"), make_data(100, 1, "train_A"))


def test_unknown_dataset_kind_raises():
    with pytest.raises(ValueError):
        make_data(10, 1, "nope")


# --- Training and serialization ----------------------------------------------

def test_training_saves_model_and_metrics(datasets, tmp_path):
    train_csv, _ = datasets
    model_path = tmp_path / "artifacts" / "model.joblib"
    metrics_path = tmp_path / "artifacts" / "train_metrics.json"

    _, metrics = train_model(train_csv, model_path, metrics_path, version="A")

    assert model_path.exists()
    assert metrics_path.exists()
    loaded = joblib.load(model_path)
    assert isinstance(loaded, LogisticRegression)
    assert json.loads(metrics_path.read_text())["model_version"] == "A"
    assert metrics["accuracy"] > 0.8


# --- Evaluation ----------------------------------------------------------------

def test_evaluation_writes_metrics(datasets, tmp_path):
    train_csv, test_csv = datasets
    model_path = tmp_path / "model.joblib"
    train_model(train_csv, model_path, tmp_path / "train.json")

    metrics_path = tmp_path / "test_metrics.json"
    metrics = evaluate_model(model_path, test_csv, metrics_path)

    saved = json.loads(metrics_path.read_text())
    assert saved == metrics
    assert {"accuracy", "f1", "n_samples"} <= saved.keys()
    assert 0.0 <= saved["accuracy"] <= 1.0
    assert saved["accuracy"] > 0.85  # test_A follows the same pattern as train_A
    assert saved["f1"] > 0.85
