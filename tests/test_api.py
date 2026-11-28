import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.train import train_model
from data.generate_data import make_data


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client backed by a freshly trained model."""
    train_csv = tmp_path / "train_A.csv"
    make_data(800, 1, "train_A").to_csv(train_csv, index=False)
    model_path = tmp_path / "model.joblib"
    train_model(train_csv, model_path, tmp_path / "metrics.json")
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as c:  # "with" runs the startup hook that loads the model
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        yield c


def test_health_with_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_health_without_model(client_without_model):
    response = client_without_model.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


@pytest.mark.parametrize("x1, x2, expected", [(2.0, 2.0, 0), (-2.0, -2.0, 0)])
def test_predict_returns_expected_label(client, x1, x2, expected):
    # The data rule is label = (x1 + x2 > 0), so clear-cut points have a known answer.
    response = client.post("/predict", json={"x1": x1, "x2": x2})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == expected
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_rejects_invalid_input(client):
    response = client.post("/predict", json={"x1": "abc"})
    assert response.status_code == 422


def test_predict_without_model_returns_503(client_without_model):
    response = client_without_model.post("/predict", json={"x1": 1.0, "x2": 1.0})
    assert response.status_code == 503
