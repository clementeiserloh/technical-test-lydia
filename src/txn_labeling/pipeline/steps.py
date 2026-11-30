"""Pipeline steps. Each step reads and writes files in the run directory, so steps can run separately.

| Step     | Inputs                                     | Outputs (in the run directory)                      |
|----------|--------------------------------------------|-----------------------------------------------------|
| prepare  | raw CSV (config.data.raw_path)             | train.pkl, test.pkl, data_manifest.json             |
| train    | train.pkl                                  | model.joblib                                        |
| evaluate | model.joblib, train.pkl, test.pkl          | metrics.json, classification_report.txt (gate)      |
| promote  | metrics.json (gate passed), train/test.pkl | <model_dir>/predictor.joblib, <model_dir>/metadata.json |

DataFrames are stored as pickles: internal, trusted artifacts produced by this pipeline only.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess  # noqa: S404 - only used to read the git commit, with a fixed command
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from txn_labeling import __version__
from txn_labeling.config import ROOT, Config
from txn_labeling.data import TARGET, file_sha256, load_raw, prepare_dataset
from txn_labeling.evaluation import check_quality_gate, holdout_metrics, report, stress_test
from txn_labeling.features import build_features
from txn_labeling.logging_utils import log_step
from txn_labeling.models import GatedTextModel
from txn_labeling.predictor import TransactionPredictor

logger = logging.getLogger(__name__)


class QualityGateError(RuntimeError):
    """The evaluated model does not meet the quality gate: it must not be promoted."""


@dataclass
class RunContext:
    config: Config
    run_dir: Path

    @classmethod
    def new(cls, config: Config, run_id: str | None = None) -> RunContext:
        run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir = config.resolve(config.paths.artifacts_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return cls(config, run_dir)

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    def path(self, name: str) -> Path:
        return self.run_dir / name


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_frame(path: Path) -> pd.DataFrame:
    """Read a DataFrame artifact written by a previous step, checking the contract."""
    frame = pd.read_pickle(path)  # noqa: S301 - internal artifact written by this pipeline
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path.name}: expected a DataFrame, got {type(frame).__name__}")
    return frame


def prepare(ctx: RunContext) -> dict[str, Any]:
    with log_step(logger, "prepare"):
        raw_path = ctx.config.resolve(ctx.config.data.raw_path)
        raw = load_raw(raw_path)
        ds = prepare_dataset(raw, ctx.config.data.test_size, ctx.config.data.seed)
        ds.train.to_pickle(ctx.path("train.pkl"))
        ds.test.to_pickle(ctx.path("test.pkl"))
        manifest = {
            "raw_path": str(raw_path.relative_to(ROOT)) if raw_path.is_relative_to(ROOT) else str(raw_path),
            "sha256": file_sha256(raw_path),
            "n_raw": ds.n_raw,
            "n_duplicates_removed": ds.n_duplicates,
            "n_refunds_rule": ds.n_refunds,
            "n_train": len(ds.train),
            "n_test": len(ds.test),
            "classes": sorted(ds.train[TARGET].unique()),
            "minor_to_major": ds.minor_to_major,
        }
        _write_json(ctx.path("data_manifest.json"), manifest)
        logger.info("prepare: %d raw rows, %d train, %d test", ds.n_raw, len(ds.train), len(ds.test))
        return manifest


def _fit(ctx: RunContext, data: pd.DataFrame) -> GatedTextModel:
    m = ctx.config.model
    return GatedTextModel(C=m.C, tau=m.tau, sim=m.sim).fit(build_features(data), data[TARGET])


def train(ctx: RunContext) -> None:
    with log_step(logger, "train"):
        train_df = _read_frame(ctx.path("train.pkl"))
        model = _fit(ctx, train_df)
        joblib.dump(model, ctx.path("model.joblib"))
        logger.info("train: fitted on %d transactions, %d classes", len(train_df), len(model.classes_))


def evaluate(ctx: RunContext) -> dict[str, Any]:
    """Hold-out metrics + robustness test, then the quality gate. Raises QualityGateError if it fails."""
    with log_step(logger, "evaluate"):
        train_df = _read_frame(ctx.path("train.pkl"))
        test_df = _read_frame(ctx.path("test.pkl"))
        model = joblib.load(ctx.path("model.joblib"))
        mapping = _read_json(ctx.path("data_manifest.json"))["minor_to_major"]

        metrics = holdout_metrics(model, train_df, test_df, mapping)
        metrics.update(stress_test(model, train_df, test_df))
        gate = check_quality_gate(metrics, ctx.config.quality_gate)
        ctx.path("classification_report.txt").write_text(report(model, test_df), encoding="utf-8")
        _write_json(
            ctx.path("metrics.json"), {"metrics": metrics, "gate_passed": gate.passed, "gate_failures": gate.failures}
        )
        logger.info("evaluate: %s", {k: round(v, 4) for k, v in metrics.items()})
        if not gate.passed:
            raise QualityGateError("quality gate failed: " + "; ".join(gate.failures))
        return metrics


def _git_commit() -> str | None:
    try:
        # fixed command, no user input
        cmd = ["git", "rev-parse", "--short", "HEAD"]  # noqa: S607 - git from PATH
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)  # noqa: S603
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def promote(ctx: RunContext) -> TransactionPredictor:
    """Build the end-to-end predictor and write it to the model directory loaded by the API."""
    with log_step(logger, "promote"):
        evaluation = _read_json(ctx.path("metrics.json"))
        if not evaluation["gate_passed"]:
            raise QualityGateError("refusing to promote a model that failed the quality gate")
        train_df = _read_frame(ctx.path("train.pkl"))
        test_df = _read_frame(ctx.path("test.pkl"))
        manifest = _read_json(ctx.path("data_manifest.json"))

        if ctx.config.training.refit_on_all_data:
            all_df = pd.DataFrame(pd.concat([train_df, test_df]))
            model = _fit(ctx, all_df)
            fitted_on = len(all_df)
        else:
            model = joblib.load(ctx.path("model.joblib"))
            fitted_on = len(train_df)

        metadata = {
            "model_version": f"{__version__}+{ctx.run_id}",
            "run_id": ctx.run_id,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "data_sha256": manifest["sha256"],
            "fitted_on_transactions": fitted_on,
            "holdout_metrics": evaluation["metrics"],
            "config": ctx.config.to_dict(),
            "versions": {
                "python": platform.python_version(),
                **{pkg: version(pkg) for pkg in ("scikit-learn", "pandas", "numpy")},
            },
        }
        predictor = TransactionPredictor(
            model=model,
            minor_to_major=manifest["minor_to_major"],
            review=ctx.config.review,
            metadata=metadata,
        )
        model_dir = ctx.config.resolve(ctx.config.paths.model_dir)
        predictor.save(model_dir)
        _write_json(model_dir / "metadata.json", metadata)
        predictor.save(ctx.run_dir)  # keep a copy with the run for audit
        logger.info("promote: model %s written to %s", metadata["model_version"], model_dir)
        return predictor
