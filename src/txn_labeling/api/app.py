"""FastAPI prediction service: one transaction in, its category out.

uv run uvicorn txn_labeling.api.app:app --port 8000
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request

from txn_labeling import __version__
from txn_labeling.api.schemas import Health, PredictionOut, TransactionIn
from txn_labeling.config import ROOT
from txn_labeling.logging_utils import setup_logging
from txn_labeling.predictor import TransactionPredictor

logger = logging.getLogger("txn_labeling.api")


def model_dir() -> Path:
    path = Path(os.environ.get("MODEL_DIR", "models/current"))
    return path if path.is_absolute() else ROOT / path


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the promoted model once at startup. If it is missing, the service still starts:
    /health reports it and /predict returns 503."""
    setup_logging()
    app.state.predictor = None
    try:
        app.state.predictor = TransactionPredictor.load(model_dir())
        logger.info("model %s loaded", app.state.predictor.metadata.get("model_version"))
    except FileNotFoundError as exc:
        logger.error("%s", exc)
    yield
    app.state.predictor = None


def _predictor(request: Request) -> TransactionPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded: run the training pipeline first")
    return predictor


def create_app() -> FastAPI:
    app = FastAPI(
        title="Transaction labeling API",
        version=__version__,
        description="Classifies a card transaction into minor / major categories, with a human-review flag.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        predictor = getattr(request.app.state, "predictor", None)
        return Health(
            status="ok",
            model_loaded=predictor is not None,
            model_version=predictor.metadata.get("model_version") if predictor else None,
        )

    @app.get("/model")
    def model_info(request: Request) -> dict:
        """Model version, training data fingerprint and hold-out metrics (no data, no configuration)."""
        meta = _predictor(request).metadata
        keys = ("model_version", "trained_at", "git_commit", "data_sha256", "fitted_on_transactions", "holdout_metrics")
        return {k: meta.get(k) for k in keys}

    # exclude_unset: `explanation` only appears when requested, while `major_category: null` (refunds) is kept
    @app.post("/predict", response_model=PredictionOut, response_model_exclude_unset=True)
    def predict(
        request: Request,
        txn: TransactionIn,
        explain: bool = Query(False, description="Add the top decision factors"),
    ) -> dict:
        predictor = _predictor(request)
        start = time.perf_counter()
        result = predictor.predict(pd.DataFrame([txn.to_row()]), explain=explain)[0]
        # Log only aggregated, non-identifying information
        logger.info(
            "predict: %s review=%s %.1fms",
            result["minor_category"],
            result["needs_review"],
            (time.perf_counter() - start) * 1000,
        )
        return {
            "transaction_id": txn.transaction_id,
            "model_version": predictor.metadata.get("model_version", "unknown"),
            **result,
        }

    return app


app = create_app()
