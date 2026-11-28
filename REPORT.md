# Assignment 2 – Continuous Integration for a Machine Learning Application

**Repository:** https://github.com/moe-hassanin/-assignment2-ml-ci

## 1. Repository and application

The application is the Assignment 1 binary classifier. `data/generate_data.py` creates synthetic datasets with two features `x1`, `x2` and a label `label = (x1 + x2 + noise > 0)`. A scikit-learn `LogisticRegression` model is trained on `train_A.csv` and evaluated on the unseen `test_A.csv`.

Changes made for Assignment 2:

- `app/train.py` and `app/predict.py` now expose `train_model()` and `evaluate_model()` functions, so tests can call them directly. The CLI interface is unchanged.
- `app/inference.py` loads the serialized model and predicts a single sample.
- `app/api.py` is a FastAPI REST API.
- `tests/` has 15 pytest tests.
- `.github/workflows/ci.yml` is the CI pipeline.

## 2. REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | `status` plus `model_loaded` (true/false) |
| POST | `/predict` | Takes `{"x1": float, "x2": float}` and returns `{"prediction": 0 or 1, "probability": float}` |

**Model loading.** On startup a FastAPI *lifespan* handler calls `load_model()`. That function reads `artifacts/model_A.joblib`, or the path in the `MODEL_PATH` environment variable. The model is loaded once and kept in memory. If no model file exists, `/health` reports `model_loaded: false` and `/predict` returns HTTP 503. Pydantic validates input, so a wrong type gives HTTP 422.

Example requests and responses (local run, `uvicorn app.api:app`):

```text
$ curl http://127.0.0.1:8000/health
{"status":"ok","model_loaded":true,"model_path":".../artifacts/model_A.joblib"}

$ curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"x1":0.5,"x2":1.2}'
{"prediction":1,"probability":0.999}
```

[Insert screenshot: Swagger UI at http://127.0.0.1:8000/docs]

## 3. Pipeline implementation

The workflow runs on every push to `main` on a GitHub-hosted `ubuntu-latest` runner:

```mermaid
flowchart LR
    A[git push to main] --> B[Checkout]
    B --> C[Set up Python 3.12]
    C --> D[Install dependencies]
    D --> E[Generate data]
    E --> F[Train model]
    F --> G[Evaluate model]
    G --> H[pytest]
    H --> I[Package app + model + metrics]
    I --> J[Upload artifact]
    J --> K{PASS / FAIL}
```

[Insert the rendered figure here if the PDF does not render Mermaid]

Implementation choices:

- The datasets and the model are **not committed**. CI regenerates them on each run, which proves the whole process can be reproduced from code.
- The evaluation step also writes the metrics into the GitHub *job summary*, so they show on the run page.
- Every step is a shell command. Any non-zero exit (for example a failed test) stops the job and marks the run failed.

## 4. Execution and results

[Insert screenshot: successful workflow run with all steps green]

Evaluation metrics produced by the pipeline:

| Dataset | Samples | Accuracy | F1 |
|---------|---------|----------|----|
| train_A (training) | 800 | 0.929 | 0.926 |
| test_A (unseen test) | 400 | 0.938 | 0.936 |

Tests: 15 passed. They cover data structure and reproducibility for every dataset type, training and joblib serialization, evaluation metrics, `/health` with and without a model, `/predict` on clear-cut points with known labels, invalid input (422), and a missing model (503).

[Insert screenshot: pytest step output]

## 5. Build artifact

Artifact `ml-app-package` holds `ml-app-<commit-sha>.tar.gz`, which contains:

```text
ml-app/
├── app/                       train, predict, inference, api
├── artifacts/
│   ├── model_A.joblib         trained model
│   ├── model_A_train_metrics.json
│   └── model_A_test_A.json    evaluation metrics
├── data/generate_data.py
├── requirements.txt
├── README.md
└── test-results.xml           JUnit test report
```

[Insert screenshot: Artifacts section of the run with download link]

## 6. Failure test

I deliberately changed one assertion in `tests/test_api.py` so it expected the wrong label (`(2.0, 2.0, 0)` instead of `1`) and pushed it.

[Insert screenshot: failed run, red "Run automated tests" step]

pytest reported 1 failed and 14 passed and exited with code 1. The step failed, so the following steps (*Package*, *Upload artifact*) were skipped. No package was published from the broken commit. After the test was restored and pushed, the next run passed again.

[Insert screenshot: run list showing failed run followed by successful run]

## 7. Conclusion

The ML application now goes through a fully automated chain on every push: data generation, training, evaluation, testing, and packaging. For ML, CI covers more than code. It also proves the *model* can be rebuilt from scratch and that it meets a minimum quality bar (the tests assert test accuracy and F1 above 0.85). The serving layer is tested against a real trained model as well. The artifact links code, model, and metrics to one commit, which is the basis for the deployment and monitoring steps in later assignments.
