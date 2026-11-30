"""MLflow tracking (local): parameters, metrics, artifacts and the registered model with signature and example.

MLflow is a development dependency: this module is only imported when tracking is enabled.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from txn_labeling.config import ROOT, Config
from txn_labeling.predictor import MODEL_FILE, TransactionPredictor

logger = logging.getLogger(__name__)

# Synthetic input example (no real transaction, no personal data)
INPUT_EXAMPLE = pd.DataFrame(
    [
        {
            "title": "CARREFOUR CITY",
            "amount_value": -23.5,
            "created_at": "2026-06-01T12:30:00Z",
            "merchant_pan_entry_method": "CHIP_CONTACTLESS",
            "digitalization_type": "apple_pay",
            "pfm_recurring_frequency": "",
        }
    ]
)


class PredictorPyfunc(mlflow.pyfunc.PythonModel):
    """MLflow wrapper around TransactionPredictor: raw transactions in, categories out."""

    def load_context(self, context) -> None:
        self.predictor = TransactionPredictor.load(Path(context.artifacts["predictor"]).parent)

    def predict(self, context, model_input: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        return to_frame(self.predictor.predict(model_input))


def to_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    cols = ["minor_category", "major_category", "confidence", "needs_review"]
    return pd.DataFrame([{c: r[c] for c in cols} for r in results])


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def log_run(config: Config, run_dir: Path, predictor: TransactionPredictor | None, metrics: dict[str, float]) -> None:
    tracking = config.tracking
    mlflow.set_tracking_uri(tracking.tracking_uri.replace("sqlite:///", f"sqlite:///{ROOT.as_posix()}/", 1))
    mlflow.set_experiment(tracking.experiment)
    with mlflow.start_run(run_name=run_dir.name):
        mlflow.log_params(_flatten(config.to_dict()))
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})  # drop NaN
        mlflow.set_tags({"run_dir": run_dir.name, "gate_passed": predictor is not None})
        for name in ("data_manifest.json", "metrics.json", "classification_report.txt"):
            if (run_dir / name).exists():
                mlflow.log_artifact(str(run_dir / name))
        if predictor is None:
            return
        mlflow.set_tags(
            {
                "model_version": predictor.metadata.get("model_version"),
                "data_sha256": predictor.metadata.get("data_sha256"),
                "git_commit": predictor.metadata.get("git_commit"),
            }
        )
        output_example = to_frame(predictor.predict(INPUT_EXAMPLE))
        mlflow.pyfunc.log_model(
            name="model",
            python_model=PredictorPyfunc(),
            artifacts={"predictor": str(run_dir / MODEL_FILE)},
            code_paths=[str(ROOT / "src" / "txn_labeling")],
            signature=infer_signature(INPUT_EXAMPLE, output_example),
            input_example=INPUT_EXAMPLE,
            registered_model_name=tracking.registered_model,
        )
        logger.info("tracking: run logged and model registered as '%s'", tracking.registered_model)
