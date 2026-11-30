"""End-to-end predictor: refund rule -> M3 -> minor -> major mapping -> human-review decision.

This object is what the pipeline promotes and what the API loads: the whole decision logic lives here, so training,
evaluation and serving cannot diverge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from txn_labeling.config import ReviewConfig
from txn_labeling.data import REFUND
from txn_labeling.explain import explain_rows
from txn_labeling.features import build_features, is_refund
from txn_labeling.models import GatedTextModel

MODEL_FILE = "predictor.joblib"


@dataclass
class TransactionPredictor:
    model: GatedTextModel
    minor_to_major: dict[str, str | None]
    review: ReviewConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, raw: pd.DataFrame, explain: bool = False) -> list[dict[str, Any]]:
        """Classify raw transactions (columns of features.INPUT_COLUMNS). One result dict per row."""
        feats = build_features(raw)
        refund = is_refund(raw).to_numpy()
        results: list[dict[str, Any]] = [{} for _ in range(len(raw))]

        for i in np.where(refund)[0]:
            results[i] = {
                "minor_category": REFUND,
                "major_category": None,
                "confidence": 1.0,
                "decided_by": "refund rule (amount > 0)",
                "needs_review": False,
                "review_reasons": [],
            }

        spend = np.where(~refund)[0]
        if len(spend):
            X = feats.iloc[spend]
            proba = self.model.predict_proba(X)
            classes = self.model.classes_[proba.argmax(axis=1)]
            confidence = proba.max(axis=1)
            similarity = self.model.similarity(X)
            by_text = self.model.decided_by_text(X)
            explanations: list[dict | None] = [None] * len(spend)
            if explain:
                explanations = self._explain(X, by_text)
            for j, i in enumerate(spend):
                reasons = []
                if confidence[j] < self.review.min_confidence:
                    reasons.append("low confidence")
                if similarity[j] < self.review.min_similarity:
                    reasons.append("unknown merchant")
                results[i] = {
                    "minor_category": str(classes[j]),
                    "major_category": self.minor_to_major.get(str(classes[j])),
                    "confidence": round(float(confidence[j]), 4),
                    "decided_by": "merchant name" if by_text[j] else "merchant name + context",
                    "needs_review": bool(reasons),
                    "review_reasons": reasons,
                }
                if explain:
                    results[i]["explanation"] = explanations[j]
        return results

    def _explain(self, X: pd.DataFrame, by_text: np.ndarray) -> list[dict | None]:
        out: list[dict | None] = [None] * len(X)
        for branch, mask in ((self.model.text_, by_text), (self.model.full_, ~by_text)):
            idx = np.where(mask)[0]
            if len(idx):
                for k, e in zip(idx, explain_rows(branch, X.iloc[idx]), strict=True):
                    out[k] = e
        return out

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / MODEL_FILE
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(directory: Path) -> TransactionPredictor:
        path = directory / MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(f"no model at {path}: run the training pipeline first")
        predictor = joblib.load(path)  # trusted artifact produced by our own pipeline
        if not isinstance(predictor, TransactionPredictor):
            raise TypeError(f"{path} does not contain a TransactionPredictor")
        return predictor
