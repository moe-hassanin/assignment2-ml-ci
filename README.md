# Assignment 2 (Plan B) – CI for a Machine Learning Application

The Logistic Regression classifier from Assignment 1 (features `x1`, `x2` → `label`),
extended with a FastAPI REST API and a GitHub Actions CI pipeline.

## Structure

```
.github/workflows/ci.yml   CI pipeline
app/train.py               train + save model (joblib) + training metrics
app/predict.py             evaluate model on a labelled CSV -> metrics JSON
app/inference.py           load model, single-sample prediction
app/api.py                 FastAPI app: GET /health, POST /predict
data/generate_data.py      synthetic dataset generator
tests/test_training.py     data generation, training, evaluation tests
tests/test_api.py          API tests
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python data/generate_data.py
python -m app.train --train data/train_A.csv --model artifacts/model_A.joblib \
    --metrics artifacts/model_A_train_metrics.json --version A
python -m app.predict --model artifacts/model_A.joblib --data data/test_A.csv \
    --metrics artifacts/model_A_test_A.json
python -m pytest -v

uvicorn app.api:app --reload      # docs at http://127.0.0.1:8000/docs
```

## API

| Method | Endpoint   | Description |
|--------|------------|-------------|
| GET    | `/health`  | Status and whether a trained model is loaded |
| POST   | `/predict` | Body `{"x1": float, "x2": float}` → `{"prediction": 0/1, "probability": float}` |

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"x1": 0.5, "x2": 1.2}'
```

The model path defaults to `artifacts/model_A.joblib` and can be overridden with `MODEL_PATH`.

## CI

On every push to `main`, the pipeline checks out the code, sets up Python 3.12, installs dependencies,
generates the data, trains and evaluates the model, runs pytest, and uploads a `.tar.gz` package
(code + model + metrics + test results) as the `ml-app-package` workflow artifact.
