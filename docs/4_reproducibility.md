# 4. Reproducing the results

This guide replays every result of the project and gives the **expected values** at each step, so that any
difference is visible immediately.

## 4.1 Prerequisites

| Requirement | Version used | Notes |
|---|---|---|
| Python | 3.12 | `requires-python = ">=3.12,<3.13"`; `.python-version` pins 3.12 |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | 0.13 | Installs the exact locked dependencies |
| Dataset | `transaction-dataset.csv` | **Not versioned**: put the provided file at the repository root |
| Docker | optional | Only to run the API image locally (the CI builds and tests it anyway) |

Check that you have the same data as the one used for the results:

```bash
sha256sum transaction-dataset.csv      # PowerShell: Get-FileHash transaction-dataset.csv
# expected: e00c3d249503c97dc64e5b014f6871e6a3114019795f0c2a7276e3cf4d5a1860
```

## 4.2 Install

```bash
uv sync                                     # .venv with the locked versions (runtime + dev)
uv run python -m ipykernel install --user --name lydia-test --display-name "Python (lydia-test)"
uv run pre-commit install                   # optional: quality hooks on every commit
```

Key library versions behind the reported numbers (pinned in `uv.lock`): scikit-learn 1.9.1, pandas 3.1.1,
numpy 2.5.5, LightGBM 4.7.0.

## 4.3 Replay the analysis (notebooks)

Run the notebooks **in order**, in Jupyter or VS Code with the `lydia-test` kernel, or from the command line:

```bash
for nb in 01_exploration 02_baselines 03_explainability 04_m3_robustness 05_boosting 06_human_review; do
  uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=lydia-test notebooks/$nb.ipynb
done
```

**Cache.** Expensive results (cross-validations, out-of-fold predictions) are stored in `cache/`:
- the cache key includes the content of `notebooks/common.py`, so a change to the shared code invalidates it;
- when only a notebook cell changes, pass that change in the `cached(...)` key (already done for the grids);
- `NO_CACHE=1` recomputes everything (recommended for a final check).

| Notebook | Duration without cache | Expected key results |
|---|---|---|
| `01_exploration` | ~1 min | 8,121 rows; 120 duplicates; 123 refunds (all `amount > 0`); 188 amounts > 1,000 €; 960 → 865 normalized names; merchant lookup 0.913 accuracy, 0.183 on unseen merchants; oracle ceiling 96.1% |
| `02_baselines` | ~5 min | Stratified CV macro-F1: B1 0.869, M1 0.905, M2 0.899; new merchants: M2 0.663; selected config `M2 C=10 cw=None`; M2 hold-out **0.935 / 0.910**; 102 errors of which 79 likely label noise |
| `03_explainability` | ~20 s | Decomposition error ~1e-15; text = 63% of decision weight; `CARREFOUR CITY` chip −40 € → `atm`, round amount +8.25 logits |
| `04_m3_robustness` | ~6 min | M2 stress → atm 0.709; selected `sim≥0.4, τ=0.6`; M3 hold-out **0.938 / 0.915**; stress → atm 0.004 |
| `05_boosting` | ~10 min | LightGBM known macro-F1 0.908–0.912, new 0.627–0.636; M3 better on every metric |
| `06_human_review` | ~1 min | P4: known merchants 3.7% reviewed → 0.956; new merchants 26% → 0.944; hold-out 2.4% → 0.946 |

With a warm cache, each notebook runs in a few seconds to about a minute.

**Selections are self-checking.** Notebooks 02 and 04 recompute their selection and `assert` that it still matches
the configuration used downstream (`M2_PARAMS`, `M3_PARAMS` in `common.py`). A change that would alter a selection
fails loudly instead of silently diverging.

## 4.4 Replay the production model

```bash
uv run txn-pipeline run
```

Expected output (about 1 minute, including MLflow logging):

```json
{
  "gate_passed": true,
  "metrics": {
    "accuracy": 0.9379, "macro_f1": 0.9147, "major_accuracy": 0.9499, "atm_recall": 1.0,
    "accuracy_known_merchants": 0.9469, "accuracy_unknown_merchants": 0.7465,
    "stress_n": 1357, "stress_to_atm": 0.0044
  }
}
```

These are exactly the notebook-04 hold-out figures. The model is then refit on all 7,881 spending transactions and
promoted to `models/current/`. Check `models/current/metadata.json`: `data_sha256` must match the hash above.

Inspect the run in MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 4.5 Replay the API checks

```bash
uv run uvicorn txn_labeling.api.app:app --port 8000
```

| Request | Expected response |
|---|---|
| `GET /health` | `{"status": "ok", "model_loaded": true, ...}` |
| `CARREFOUR CITY`, −23.5 €, contactless, Apple Pay | `supermarkets` / `groceries`, confidence ≈ 0.97, `needs_review: false` |
| `CARREFOUR CITY`, −40 €, `CHIP`, no wallet (the M2 failure case) | `supermarkets`, `decided_by: "merchant name"` |
| `BOULANGERIE PAUL`, −4.2 € | `needs_review: true`, reasons `low confidence` and `unknown merchant` |
| any title, `amount_value: 13.49` | `refund`, `major_category: null` |
| `amount_value: "abc"` | HTTP 422 |

Example: see [industrialization § 3.5](3_industrialization.md#35-prediction-api).

## 4.6 Replay the tests and quality checks

```bash
uv run pytest --cov                       # 48 passed with the dataset present, 87% coverage
uv run pytest -m "not requires_data"      # what the CI runs (46 tests, no real data needed)
uv run pre-commit run --all-files         # Ruff, format, ty, hygiene hooks: all "Passed"
```

`tests/test_real_data.py` is the bridge between the notebooks and the package. It re-runs the pipeline on the real
data and checks the notebook-04 scores within ±0.002.

## 4.7 Determinism

- **Seeds**: every split and every stochastic model uses `random_state = 42` (config `data.seed`, `SEED` in
  `common.py`).
- **Versions**: `uv.lock` pins every package, and `--frozen` is used in CI and Docker.
- **Logistic regressions** (M1, M2, M3, solver lbfgs) are deterministic: the pipeline reproduced the notebook
  scores to the last digit.
- **LightGBM** (notebook 05 only) is multithreaded; tiny variations are possible on different hardware. They would
  not change the conclusion (M3 is better on every metric by a clear margin).
- **What a seed does not cover**: the data version (hence the SHA-256 check) and the library versions (hence the
  lockfile). Both are recorded with every promoted model.

## 4.8 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: dataset not found` | Put `transaction-dataset.csv` at the repository root |
| Notebook: kernel `lydia-test` not found | Run the `ipykernel install` command of section 4.2 |
| `uv: command not found` | Install uv (official installer) or use `python -m uv` if it was installed with pip |
| A notebook is slow | The cache was invalidated (shared code changed) or `NO_CACHE=1` is set; the first run recomputes |
| `AssertionError: update M2_PARAMS / M3_PARAMS` | A change altered a model selection: update `common.py` and `conf/config.yaml` consistently |
| `QualityGateError` from the pipeline | The trained model does not meet `quality_gate`; nothing was promoted (exit code 1). Check `artifacts/<run>/metrics.json` |
| API `/predict` returns 503 | No promoted model: run `uv run txn-pipeline run` first, or set `MODEL_DIR` |
| pre-commit fixes line endings on Windows | Expected once: `.gitattributes` enforces LF, the hook normalizes files written with CRLF |
| MLflow prints an "agent hint" message | Informational output of the MLflow library; silence it with `MLFLOW_DISABLE_AGENT_HINT=1` |
| Docker: `cannot find the file specified` (Windows) | Docker Desktop is not running; the CI builds and smoke-tests the image anyway |
