# Transaction labeling — Lydia technical test

Classify a card transaction into `minor_category` (12 classes) and `major_category` (8 classes) from the
information available at transaction time, and serve the model through a prediction API.

## The solution in short

- **Refunds** are handled by a deterministic rule: a positive amount is a refund (exact on the data).
- **Spending transactions** are classified by **M3**, a gated pair of logistic regressions on character n-grams of
  the merchant name:
  - the **text-only model** decides when the merchant is known (or close to a known one) and the model is confident;
  - otherwise a **text + context model** (amount, entry method, wallet, hour, recurrence) decides.
- **`major_category`** is derived from the predicted minor category (the hierarchy is deterministic).
- **Human review** is requested when the confidence is below 0.5 or the merchant is unknown.

| Hold-out (1,577 transactions, never used for any choice) | Accuracy | Macro-F1 |
|---|---|---|
| Merchant lookup baseline | 0.913 | 0.874 |
| **M3, fully automatic** | **0.938** | **0.915** |
| **M3 + human review** (2.4% of transactions reviewed) | **0.946** on the rest | **0.924** |

- **Ceiling**: around 96%, because about 4% of the labels are noisy. About 3 remaining errors out of 4 are label
  noise.
- **Robustness**: known merchants paid by inserted card with a round amount are no longer mistaken for ATM
  withdrawals (0.4% instead of 71% with the previous model).

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and the provided
`transaction-dataset.csv` at the repository root (the data is not versioned).

```bash
uv sync                                    # install the locked dependencies
uv run txn-pipeline run                    # train, evaluate, quality gate, promote the model (+ MLflow)
uv run uvicorn txn_labeling.api.app:app    # serve on http://localhost:8000 (interactive docs: /docs)
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"title": "CARREFOUR CITY", "amount_value": -23.5, "created_at": "2026-06-01T12:30:00Z",
       "merchant_pan_entry_method": "CHIP_CONTACTLESS", "digitalization_type": "apple_pay"}'
```

```json
{"minor_category": "supermarkets", "major_category": "groceries", "confidence": 0.9688,
 "decided_by": "merchant name", "needs_review": false, "review_reasons": [], "model_version": "0.1.0+..."}
```

Add `?explain=true` to get the decision factors. With Docker:

```bash
docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" ghcr.io/clementeiserloh/technical-test-lydia:latest
```

## Documentation

| Document | Content |
|---|---|
| [1. Analysis](docs/1_analysis.md) | Data quality, personal data, target structure, signals, label noise: what was found and the decision each finding led to |
| [2. Modeling](docs/2_modeling.md) | Framing and metrics, the three evaluation protocols, every iteration (baselines → M1 → M2 → M3), tuning and ablations, error analysis, **explainability**, **robustness simulations**, boosting, **human-review thresholds**, decision log |
| [3. Industrialization](docs/3_industrialization.md) | Architecture, typed config, pipeline steps and contracts, quality gate, MLflow, **API contract**, Docker, tests, CI, **MLOps practices applied and deliberate deviations**, pre-production checklist |
| [4. Reproducibility](docs/4_reproducibility.md) | How to replay every result step by step, **with the expected values**, durations, determinism and troubleshooting |
| [5. Going further](docs/5_going_further.md) | Embeddings, LLMs and System One models (Jev) for unseen merchants: interest, integration, evaluation plan, risks |

## How the model was built

Each step was triggered by a measured problem in the previous one (details in [modeling](docs/2_modeling.md)):

1. **Exploration.** Duplicates, refund rule, deterministic hierarchy, long tail of merchant names, ~4% label
   noise, PII. Decisions: deduplicate, refund rule, predict the minor category only, character n-grams, no PII.
2. **Baselines.** A merchant lookup is strong on known merchants (0.95) but useless on new ones (0.18). Every
   model is therefore evaluated on known merchants, new merchants (CV grouped by merchant) and over time.
3. **M1 / M2.** Character n-grams handle spelling variants. Context features help a lot on new merchants.
   `card_name` hurts and is dropped. Hyperparameters are selected on the mean of the two protocols.
4. **Explainability.** An exact logit decomposition shows that a round amount paid by inserted card can override
   a clear merchant name (`CARREFOUR CITY` → `atm`).
5. **Robustness simulations.** On known unambiguous merchants forced to "chip, −40 €", M2 predicts `atm` 71% of
   the time. The hold-out alone hid this production risk.
6. **M3.** Trust the text alone only for merchants close to known ones. Robustness is fixed (0.4%) with no loss
   elsewhere. The thresholds were selected by a rule stated before looking at the results.
7. **Boosting.** LightGBM is below M3 on every metric, so the simpler and exactly explainable M3 is kept.
8. **Human review.** Review pays off on new merchants (accuracy 0.83 → 0.94 with 26% reviewed). Selected policy:
   confidence < 0.5 or unknown merchant.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/01…06` | The analysis, executed (outputs kept on purpose). `common.py`: research code shared by the notebooks |
| `src/txn_labeling/` | Production package: features, models, predictor, evaluation, explanations, `pipeline/` (training CLI, MLflow), `api/` (FastAPI) |
| `conf/config.yaml` | Single typed configuration: data, model, review policy, quality gate, paths, tracking |
| `tests/` | Unit, contract, pipeline, API and real-data regression tests (48 tests, 87% coverage) |
| `pyproject.toml`, `uv.lock` | Dependencies (runtime vs dev), Ruff / ty / pytest configuration |
| `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `Dockerfile` | Quality hooks, CI (quality, tests, image build + smoke test + publication), runtime image |

## Quality

```bash
uv run pre-commit run --all-files    # Ruff (lint + format), ty, hygiene hooks, lockfile check
uv run pytest --cov                  # tests + coverage
```

The CI runs the same checks on every push, then builds, runs and smoke-tests the Docker image.
