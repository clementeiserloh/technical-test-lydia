# 3. Industrialization: from notebooks to a tested, traceable service

This document describes how the model selected in the notebooks (M3 + review policy P4, see
[modeling](2_modeling.md)) is turned into a training pipeline and a prediction API, and which MLOps practices are
applied.

## 3.1 Architecture

```
conf/config.yaml                  single, typed configuration
src/txn_labeling/
├── config.py                     YAML -> frozen dataclasses, validated at load time
├── features.py                   input contract + feature engineering (pure functions of one transaction)
├── data.py                       loading, dedup, refund rule, minor -> major mapping, hold-out split
├── models.py                     M2 (text + context LR) and M3 (GatedTextModel)
├── predictor.py                  TransactionPredictor: refund rule -> M3 -> mapping -> review decision
├── evaluation.py                 hold-out metrics, stress test, quality gate
├── explain.py                    exact per-prediction explanations
├── logging_utils.py              logging setup and step timing (no PII)
├── pipeline/                     ORCHESTRATION
│   ├── steps.py                  prepare -> train -> evaluate (gate) -> promote, with file contracts
│   ├── tracking.py               MLflow: params, metrics, artifacts, registered model
│   └── cli.py                    `txn-pipeline` command
└── api/                          SERVING
    ├── schemas.py                request / response contracts (pydantic)
    └── app.py                    FastAPI app (factory + lifespan model loading)
tests/                            unit, contract, pipeline, API, real-data regression
Dockerfile                        INFRASTRUCTURE: runtime image of the API
.github/workflows/ci.yml          CI: quality, tests, image build + smoke test + publication
```

The guiding principle is to **separate the ML logic, the orchestration and the infrastructure**:
- the ML modules contain no orchestration or path handling, so they are easy to test and change;
- the pipeline only chains steps;
- Docker and the CI know nothing about the model.

**One object carries the whole decision logic.** The refund rule, M3, the minor → major mapping and the review
policy all live in `TransactionPredictor`. This is the object the pipeline promotes and the API loads, so training,
evaluation and serving share one code path: there is **no train/serve skew**. Features are pure functions of a
single transaction, so the same code builds a training matrix and a one-row API request.

## 3.2 Configuration

All parameters live in [`conf/config.yaml`](../conf/config.yaml). It is loaded into **frozen, typed dataclasses**
([`config.py`](../src/txn_labeling/config.py)), and errors surface at load time rather than after an expensive run:
- unknown keys are rejected;
- out-of-range values are rejected (`test_size` outside ]0, 1[, `tau` outside [0, 1], `C` ≤ 0);
- missing required sections are reported.

| Section | Keys | Role |
|---|---|---|
| `data` | `raw_path`, `test_size`, `seed` | Input CSV, hold-out size, random seed |
| `model` | `C`, `tau`, `sim` | M3 hyperparameters (selected in notebooks 02 and 04) |
| `review` | `min_confidence`, `min_similarity` | Human review policy P4 (notebook 06) |
| `quality_gate` | `min_macro_f1`, `min_accuracy`, `min_atm_recall`, `max_stress_to_atm` | Promotion conditions |
| `training` | `refit_on_all_data` | Refit on train + hold-out after the gate passes |
| `paths` | `artifacts_dir`, `model_dir` | Run outputs, promoted model |
| `tracking` | `enabled`, `tracking_uri`, `experiment`, `registered_model` | MLflow |

An alternative file can be used with `--config` or the `TXN_CONFIG` environment variable. The CI uses this to
train on synthetic data.

## 3.3 Training pipeline

```bash
uv run txn-pipeline run                       # all steps + MLflow
uv run txn-pipeline run --no-tracking         # without MLflow
uv run txn-pipeline evaluate --run-id <run>   # a single step on an existing run directory
```

Each step reads and writes files in `artifacts/<run_id>/`, so steps can be re-run individually and their outputs
inspected:

| Step | Inputs | Outputs | Checks |
|---|---|---|---|
| `prepare` | raw CSV | `train.pkl`, `test.pkl`, `data_manifest.json` (SHA-256 of the data, counts, classes, mapping) | Required columns, minor → major is a function |
| `train` | `train.pkl` | `model.joblib` (M3 fitted on the train split) | Artifact type checked when read |
| `evaluate` | model, train / test | `metrics.json`, `classification_report.txt` | **Quality gate: the run fails if it is not met** |
| `promote` | gate passed | `models/current/predictor.joblib` + `metadata.json`, copy in the run directory | Refuses a model that failed the gate |

**Quality gate.** It is evaluated on the hold-out, and global accuracy alone is not enough: the classes are
imbalanced, and the robustness problem found in notebook 04 must never come back.

| Metric | Threshold | Current model |
|---|---|---|
| macro-F1 | ≥ 0.88 | 0.915 |
| accuracy | ≥ 0.92 | 0.938 |
| ATM recall | ≥ 0.95 | 1.000 |
| stress test → atm | ≤ 0.05 | 0.004 |

A missing metric (NaN) **fails** the gate: it can never pass silently. If the gate fails, nothing is promoted and
the command exits with code 1. The thresholds are proposals, to be approved by the business.

**Refit before promotion.** Once the gate has passed on the hold-out, the model is refit on all the data (train +
hold-out) before promotion, which uses 25% more examples. The evaluated metrics stay attached to the promoted model
in its metadata.

**Traceability.** `models/current/metadata.json` records:
- the model version (`<package version>+<run id>`) and training date;
- the **git commit** and the **SHA-256 of the training data**;
- the number of training transactions and the hold-out metrics;
- the full configuration and the Python / scikit-learn / pandas / numpy versions.

## 3.4 Experiment tracking (MLflow)

MLflow runs locally: runs and the model registry live in `mlflow.db` (SQLite), and artifacts in `mlruns/`. Each
pipeline run logs:
- the **configuration** as parameters, and the **metrics**;
- the data manifest, the metrics file and the classification report as artifacts;
- tags: run directory, gate result, model version, data hash, git commit;
- the **model in the registry** (`txn-labeling-m3`), as a pyfunc wrapper around `TransactionPredictor` (raw
  transactions in, categories out), with a **signature** and a **synthetic input example**. No real transaction is
  logged.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

MLflow is a **development** dependency: it serves training and tracking. The API image does not need it, because
it loads the promoted `predictor.joblib`.

## 3.5 Prediction API

```bash
uv run uvicorn txn_labeling.api.app:app --port 8000     # interactive docs: http://localhost:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Classify **one** transaction. `?explain=true` adds the decision factors |
| `GET /health` | Liveness and model status (always 200) |
| `GET /model` | Model version, training date, git commit, data hash, hold-out metrics (no data, no config) |

**Request body**

| Field | Required | Notes |
|---|---|---|
| `title` | yes, or `merchant_name` | Label shown to the customer; `merchant_name` is used if missing |
| `amount_value` | yes | Signed amount: negative = spending, positive = refund |
| `created_at` | yes | ISO 8601 |
| `merchant_pan_entry_method` | no (default `none`) | e.g. `CHIP_CONTACTLESS`, `CHIP`, `CARD_ON_FILE`, `MANUAL` |
| `digitalization_type` | no (default `none`) | e.g. `apple_pay`, `google_pay` |
| `pfm_recurring_frequency` | no | `monthly` or empty |
| `amount_currency` | no (default `EUR`) | Only EUR is supported: the model was trained on EUR only |
| `transaction_id` | no | Echoed back |

**Any other field is accepted and ignored**, so a full dataset row can be posted as is. Ignored fields, including
`member_id` and `member_name`, are **never logged**, and a test enforces it.

**Response body**

| Field | Meaning |
|---|---|
| `minor_category`, `major_category` | Predicted categories (`major_category` is `null` for refunds) |
| `confidence` | Probability of the predicted class (1.0 for the refund rule) |
| `decided_by` | `refund rule (amount > 0)`, `merchant name` (M3 text branch) or `merchant name + context` |
| `needs_review`, `review_reasons` | Policy P4: `low confidence` (< 0.5) and / or `unknown merchant` (similarity < 0.4) |
| `model_version` | Version of the model that answered |
| `explanation` (if `explain=true`) | Runner-up class and the top 3 factors with their contribution in logit points |

**Example**

```bash
curl -X POST "localhost:8000/predict?explain=true" -H "Content-Type: application/json" -d '{
  "transaction_id": "tx-1", "title": "CARREFOUR CITY", "amount_value": -40, "created_at": "2026-06-01T12:30:00Z",
  "merchant_pan_entry_method": "CHIP", "digitalization_type": "none"}'
```

```json
{
  "transaction_id": "tx-1",
  "minor_category": "supermarkets",
  "major_category": "groceries",
  "confidence": 0.9688,
  "decided_by": "merchant name",
  "needs_review": false,
  "review_reasons": [],
  "model_version": "0.1.0+20261130T153809Z",
  "explanation": {"runner_up": "restaurants", "top_factors": [
    {"factor": "merchant name", "contribution": 4.78}, {"factor": "class prior", "contribution": -0.71}]}
}
```

This is exactly the transaction M2 misclassified as `atm`. M3 decides it on the known merchant name.

**Error handling**

| Situation | Response |
|---|---|
| Invalid input (non-numeric amount, bad date, non-EUR, no title nor merchant name) | **422** with the validation details |
| No promoted model | The service still starts; `/health` reports `model_loaded: false`; `/predict` returns **503** |

**Design choices**
- **The model is loaded once at startup** (FastAPI lifespan), and the app is built by a factory (`create_app()`), so
  each instance has its own state. This bug was found by the tests and fixed.
- **Logs** contain the predicted class, the review flag and the latency only.
- **Latency**: about 10 to 140 ms per transaction measured locally (single requests, laptop, no tuning). It is
  dominated by the merchant-similarity search over the known merchants; an approximate nearest-neighbour index would
  be the next optimization at a larger scale.

## 3.6 Docker

```bash
docker build -t txn-labeling-api .
docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" txn-labeling-api
```

- **Runtime dependencies only** (`uv sync --frozen --no-dev`): no MLflow, notebooks or test tools.
- **Dependencies installed in a separate layer** before the code, so the cache is reused when only the code changes.
- **Non-root user**, **health check** on `/health`.
- **The model is mounted read-only, not baked in**: a new model does not require a new image, and the image
  contains no data.

The CI builds the image on every push and **smoke-tests the running container**: it trains a model on synthetic
data, mounts it, and checks `/health`, a prediction and a 422. On `main`, it publishes the image to the GitHub
Container Registry (`ghcr.io/clementeiserloh/technical-test-lydia`).

## 3.7 Code quality

```bash
uv run pre-commit run --all-files     # everything below except pytest
uv run pytest --cov                   # tests + coverage
uv run ty check src                   # type check only
```

| Tool | Configuration | What it enforces |
|---|---|---|
| **Ruff** | `pyproject.toml` | Lint: pyflakes, pycodestyle, bugbear, pyupgrade, naming, simplifications, **bandit security rules**, no stray `print`, pathlib. Import sorting. Formatting (line length 120) |
| **ty** | `pyproject.toml` | Static types of `src/` (it found and helped fix 10 real issues, e.g. artifacts that could be read as a Series) |
| **pre-commit** | `.pre-commit-config.yaml` | Ruff, ruff-format, ty, merge conflicts, trailing whitespace, end of file, LF line endings, debug statements, **private keys**, YAML/TOML/JSON validity, large files, `uv.lock` in sync with `pyproject.toml` |
| **.gitattributes** | | LF line endings everywhere (consistent between Windows and the Linux CI) |

## 3.8 Tests

48 tests, 87% coverage. The CI requires ≥ 85%.

| File | What it covers |
|---|---|
| `test_features.py` | Normalization, merchant key, single-row features, amount clipping, missing optional values, **input contract** (missing column, non-numeric amount, bad date), refund rule |
| `test_data_and_config.py` | Config loading and **validation errors**, dedup, refund removal, stratified split, minor → major must be a function |
| `test_models_and_predictor.py` | Valid probabilities, learning, **the M3 robustness fix** (a known name with "chip + round amount" stays `supermarkets`), unknown merchant → context and review, refund rule, explanations, batch order, save / load |
| `test_pipeline.py` | Full pipeline on synthetic data, traceability (data hash, refit), **the quality gate blocks promotion**, NaN fails the gate, CLI |
| `test_api.py` | Health, model info, prediction, explanation, refund, `merchant_name` fallback, **a full row with PII is accepted and the PII is not logged**, 422 cases, 503 without a model |
| `test_real_data.py` | *(only when the dataset is present)* Dataset preparation matches the EDA, and **the package reproduces the notebook-04 hold-out scores** (0.938 / 0.915, stress ≤ 1%, ATM recall ≥ 0.99) |

**Test data.** The tests run on a synthetic dataset generated by a fixture (see
[modeling § 2.11](2_modeling.md#211-simulated-data-for-the-tests)), so the CI needs no data. The real-data tests
are marked `requires_data` and skipped when the CSV is absent.

## 3.9 Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push to `main` and on every pull request:

| Job | Steps |
|---|---|
| `quality` | `uv sync --frozen` → `pre-commit run --all-files` (Ruff, format, ty, hygiene hooks) |
| `tests` | `uv sync --frozen` → `pytest` with coverage ≥ 85% → coverage report uploaded as an artifact |
| `docker` (after both) | Train a model on synthetic data → build the image → run it → smoke test (`/health`, prediction, 422) → on `main`, publish to GHCR |

Read-only permissions by default; `packages: write` only for the job that publishes the image.

## 3.10 MLOps practices applied

| Practice | How it is applied |
|---|---|
| Separate ML logic, orchestration and infrastructure | Section 3.1 |
| Portable steps with explicit input/output contracts | File-based steps in a run directory; contracts documented and checked at runtime |
| Pipeline as a graph with a quality control | `prepare → train → evaluate → promote`; promotion only if the gate passes |
| Centralized, typed configuration | One YAML, frozen dataclasses, validated at load time |
| Deterministic dependencies | `uv` + versioned `uv.lock`; `--frozen` in CI and Docker; runtime vs `dev` groups |
| Reproducibility and traceability | Fixed seeds; data SHA-256, git commit, library versions and config stored with the model and in MLflow; model registry with signature and input example |
| Train / validation / test discipline | Selection by CV and out-of-fold only; hold-out used once; stratified, grouped and temporal protocols |
| Use the cache with care | Notebook cache keyed on the shared code (invalidated when it changes); `NO_CACHE=1` for a full recomputation |
| Automated quality checks | Ruff, ty, pre-commit, pytest + coverage, CI; business tests (robustness fix, gate, PII) and not just smoke tests |
| Secrets | None needed. The private-key hook is an extra safety net; GHCR uses the CI's ephemeral token |
| Careful logging | Step names, sizes, durations and aggregated metrics; never rows, PII or tokens; errors logged and re-raised, never hidden |

**Deliberate deviations**, documented rather than silently skipped:
- **Notebook outputs are kept** (no `nbstripout`): the executed notebooks are an analysis deliverable for the
  reviewers.
- **No Hydra, SageMaker, Terraform or SonarQube**, because this is a local project:
  - a typed YAML config plays Hydra's role;
  - the pipeline runs locally with the same step contracts it would have in an orchestrator;
  - Ruff's bandit rules plus ty cover part of SonarQube's scope.
- **MLflow is a dev dependency**, to keep the serving image light.

## 3.11 Pre-production checklist

- [x] Configuration centralized and validated at load time; no example values left.
- [x] Contract of each step (inputs, outputs) documented and tested.
- [x] Train / test split consistent with the problem, no leakage (dedup before split, hold-out used once).
- [ ] Metrics, thresholds and promotion conditions **approved by the business** (proposals in `conf/config.yaml`).
- [x] Reproducible execution; model traceable in MLflow (data hash, git commit, versions).
- [x] Business tests, lint, typing and regression tests in CI.
- [x] No secrets in the repository or logs; PII never logged.
- [ ] Hosting, monitoring and retraining schedule defined with the platform team.
- [ ] Review volume validated with the operations team.

## 3.12 What production would add

- **Monitoring**:
  - class mix drift;
  - share of unknown merchants and review rate (the operational cost);
  - confidence distribution and latency;
  - agreement between the model and human reviewers (the best online estimate of accuracy).
- **Feedback loop**: reviewed labels and customer re-categorizations become clean training labels and enrich the
  known-merchant set, so the review volume decreases over time.
- **Retraining**: scheduled, gated by the same quality gate, with the previous model kept for rollback.
- **Calibration**: an isotonic calibration on out-of-fold predictions before displaying the confidence as a
  probability.
- **Scale**: an approximate nearest-neighbour index for the merchant similarity, and batch endpoints for back-fills.
