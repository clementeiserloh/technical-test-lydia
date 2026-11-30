"""Data loading, cleaning and splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from txn_labeling.features import is_refund

TARGET = "minor_category"
MAJOR = "major_category"
REFUND = "refund"


@dataclass
class Dataset:
    """Spending transactions (refunds removed, handled by a rule) split into train / hold-out."""

    train: pd.DataFrame
    test: pd.DataFrame
    minor_to_major: dict[str, str | None]
    n_raw: int
    n_duplicates: int
    n_refunds: int


def file_sha256(path: Path) -> str:
    """Fingerprint of the input data, logged with every run for traceability."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path} (put the provided CSV at the repository root)")
    return pd.read_csv(path, keep_default_na=False, dtype={"transaction_id": str, "member_id": str})


def minor_to_major_mapping(df: pd.DataFrame) -> dict[str, str | None]:
    """The hierarchy is deterministic: each minor category maps to exactly one major (refund -> None)."""
    spend = df[df[TARGET] != REFUND]
    majors = spend.groupby(TARGET)[MAJOR].agg(lambda s: sorted(set(s)))
    ambiguous = majors[majors.map(len) != 1]
    if not ambiguous.empty:
        raise ValueError(f"minor -> major is not a function for: {list(ambiguous.index)}")
    mapping: dict[str, str | None] = {minor: values[0] for minor, values in majors.items()}
    mapping[REFUND] = None
    return mapping


def prepare_dataset(raw: pd.DataFrame, test_size: float, seed: int) -> Dataset:
    """Deduplicate on ref_id, remove refunds (rule), stratified hold-out split."""
    df = raw.drop_duplicates(subset="ref_id").reset_index(drop=True)
    refunds = is_refund(df)
    spend = df[~refunds]
    train, test = train_test_split(spend, test_size=test_size, stratify=spend[TARGET], random_state=seed)
    return Dataset(
        train=train,
        test=test,
        minor_to_major=minor_to_major_mapping(df),
        n_raw=len(raw),
        n_duplicates=len(raw) - len(df),
        n_refunds=int(refunds.sum()),
    )
