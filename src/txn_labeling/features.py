"""Feature engineering: pure functions of a single transaction.

The same code builds features for training (a full DataFrame) and for the API (a one-row DataFrame), so there is
no train/serve skew. Statistics learned from data (TF-IDF vocabulary, scaling) live inside the fitted models.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Input contract: raw columns needed to classify a transaction (everything else is ignored)
INPUT_COLUMNS = [
    "title",
    "amount_value",
    "created_at",
    "merchant_pan_entry_method",
    "digitalization_type",
    "pfm_recurring_frequency",
]

TEXT = "text"
MERCHANT_KEY = "merchant_key"
CONTEXT_CAT = ["entry_method", "digitalization"]
CONTEXT_NUM = ["is_monthly", "log_amount", "is_round", "hour_sin", "hour_cos"]

AMOUNT_CLIP_EUR = 1000.0  # ~2% of amounts are implausible (up to 400k EUR): beyond this value it is not trusted


def normalize_title(title: str) -> str:
    """Text used by the TF-IDF: uppercase, digit runs -> '0', punctuation -> space."""
    s = str(title).upper()
    s = re.sub(r"\d+", " 0 ", s)
    s = re.sub(r"[^A-Z0 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def merchant_key(title: str) -> str:
    """Coarse merchant identity (letters only): MC DONALD'S, MC DONALD S, MCDONALDS 921 -> MCDONALDS."""
    return re.sub(r"[^A-Z]", "", str(title).upper())


def validate_input(raw: pd.DataFrame) -> None:
    """Raise ValueError if the input contract is not met."""
    missing = [c for c in INPUT_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing input column(s): {missing}")
    amounts = pd.to_numeric(raw["amount_value"], errors="coerce")
    if amounts.isna().any():
        raise ValueError("amount_value must be numeric")
    dates = pd.to_datetime(raw["created_at"], utc=True, errors="coerce")
    if dates.isna().any():
        raise ValueError("created_at must be an ISO 8601 datetime")


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw transactions -> model features (one row per transaction, same index)."""
    validate_input(raw)
    amount = pd.to_numeric(raw["amount_value"]).abs()
    hour = pd.to_datetime(raw["created_at"], utc=True).dt.hour
    return pd.DataFrame(
        {
            TEXT: raw["title"].fillna("").map(normalize_title),
            MERCHANT_KEY: raw["title"].fillna("").map(merchant_key),
            "entry_method": raw["merchant_pan_entry_method"].fillna("none").astype(str),
            "digitalization": raw["digitalization_type"].fillna("none").astype(str),
            "is_monthly": (raw["pfm_recurring_frequency"].fillna("") == "monthly").astype(int),
            "log_amount": np.log10(amount.clip(upper=AMOUNT_CLIP_EUR) + 1),
            "is_round": ((amount % 10 == 0) & (amount > 0)).astype(int),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
        },
        index=raw.index,
    )


def is_refund(raw: pd.DataFrame) -> pd.Series:
    """Deterministic refund rule: a positive amount is a refund (exact on the labeled data, notebook 01)."""
    return pd.to_numeric(raw["amount_value"]) > 0
