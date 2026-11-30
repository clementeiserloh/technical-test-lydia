"""Evaluation: hold-out metrics, robustness tests and the quality gate that blocks promotion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from txn_labeling.config import QualityGateConfig
from txn_labeling.data import TARGET
from txn_labeling.features import build_features, merchant_key

# Robustness test (notebook 04): known, unambiguous merchants forced to "inserted chip, no wallet, -40 EUR".
# A robust model must not send them to `atm` because of the round amount.
CHIP_ROUND = {"merchant_pan_entry_method": "CHIP", "digitalization_type": "none", "amount_value": -40.0}


@dataclass
class GateResult:
    passed: bool
    failures: list[str]


def holdout_metrics(model, train: pd.DataFrame, test: pd.DataFrame, minor_to_major: dict) -> dict[str, float]:
    y_true = test[TARGET].to_numpy()
    y_pred = model.predict(build_features(test))
    major = np.vectorize(lambda c: str(minor_to_major[c]))
    known = test["title"].map(merchant_key).isin(set(train["title"].map(merchant_key))).to_numpy()
    is_atm = y_true == "atm"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "major_accuracy": float(accuracy_score(major(y_true), major(y_pred))),
        "atm_recall": float((y_pred[is_atm] == "atm").mean()) if is_atm.any() else float("nan"),
        "accuracy_known_merchants": float(accuracy_score(y_true[known], y_pred[known])) if known.any() else np.nan,
        "accuracy_unknown_merchants": float(accuracy_score(y_true[~known], y_pred[~known]))
        if (~known).any()
        else float("nan"),
    }


def stress_test(model, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    """Share of known unambiguous non-ATM merchants predicted `atm` under CHIP_ROUND (lower is better)."""
    usual = train.groupby(train["title"].map(merchant_key))[TARGET].agg(lambda s: s.mode().iloc[0])
    keys = test["title"].map(merchant_key)
    selected = test[(test[TARGET] != "atm") & (keys.map(usual) == test[TARGET])]
    if selected.empty:
        return {"stress_n": 0, "stress_to_atm": float("nan")}
    pred = model.predict(build_features(selected.assign(**CHIP_ROUND)))
    return {"stress_n": len(selected), "stress_to_atm": float((pred == "atm").mean())}


def report(model, test: pd.DataFrame) -> str:
    return classification_report(test[TARGET], model.predict(build_features(test)), digits=3, zero_division=0)


def check_quality_gate(metrics: dict[str, float], gate: QualityGateConfig) -> GateResult:
    checks = [
        ("macro_f1", ">=", gate.min_macro_f1),
        ("accuracy", ">=", gate.min_accuracy),
        ("atm_recall", ">=", gate.min_atm_recall),
        ("stress_to_atm", "<=", gate.max_stress_to_atm),
    ]
    failures = []
    for name, op, threshold in checks:
        value = metrics.get(name, float("nan"))
        ok = value >= threshold if op == ">=" else value <= threshold
        if not ok:  # NaN fails too: a missing metric must never pass the gate silently
            failures.append(f"{name}={value:.3f} (required {op} {threshold})")
    return GateResult(passed=not failures, failures=failures)
