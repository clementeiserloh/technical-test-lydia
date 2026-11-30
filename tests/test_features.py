import pandas as pd
import pytest

from txn_labeling.features import build_features, is_refund, merchant_key, normalize_title


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("MC DONALD'S", "MC DONALD S"),
        ("UBR* PENDING.UBER.COM", "UBR PENDING UBER COM"),
        ("MCDONALDS 921", "MCDONALDS 0"),
        ("  carrefour   city ", "CARREFOUR CITY"),
        ("", ""),
    ],
)
def test_normalize_title(title, expected):
    assert normalize_title(title) == expected


def test_merchant_key_merges_spelling_variants():
    variants = ["MC DONALD'S", "MC DONALD S", "MCDONALDS 921", "mcdonalds"]
    assert {merchant_key(v) for v in variants} == {"MCDONALDS"}


def test_build_features_single_row(one_txn):
    feats = build_features(pd.DataFrame([one_txn]))
    row = feats.iloc[0]
    assert row["text"] == "CARREFOUR CITY"
    assert row["merchant_key"] == "CARREFOURCITY"
    assert row["is_round"] == 0
    assert row["is_monthly"] == 0
    assert -1 <= row["hour_sin"] <= 1


def test_round_amount_and_clipping(one_txn):
    rows = pd.DataFrame([{**one_txn, "amount_value": -40.0}, {**one_txn, "amount_value": -400_000.0}])
    feats = build_features(rows)
    assert feats["is_round"].tolist() == [1, 1]
    # implausible amounts are clipped: 400k EUR is treated like 1000 EUR
    assert feats["log_amount"].iloc[1] == pytest.approx(
        build_features(rows.assign(amount_value=-1000.0))["log_amount"].iloc[1]
    )


def test_missing_optional_values_are_tolerated(one_txn):
    feats = build_features(pd.DataFrame([{**one_txn, "pfm_recurring_frequency": None, "digitalization_type": None}]))
    assert feats["digitalization"].iloc[0] == "none"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"amount_value": "abc"}, "numeric"),
        ({"created_at": "not a date"}, "ISO 8601"),
    ],
)
def test_invalid_input_is_rejected(one_txn, change, message):
    with pytest.raises(ValueError, match=message):
        build_features(pd.DataFrame([{**one_txn, **change}]))


def test_missing_column_is_rejected(one_txn):
    with pytest.raises(ValueError, match="missing input column"):
        build_features(pd.DataFrame([{k: v for k, v in one_txn.items() if k != "title"}]))


def test_refund_rule(one_txn):
    rows = pd.DataFrame([one_txn, {**one_txn, "amount_value": 12.0}])
    assert is_refund(rows).tolist() == [False, True]
