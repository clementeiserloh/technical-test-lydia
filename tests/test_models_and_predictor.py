import numpy as np
import pandas as pd
import pytest

from txn_labeling.config import ReviewConfig
from txn_labeling.data import prepare_dataset
from txn_labeling.features import build_features
from txn_labeling.models import GatedTextModel
from txn_labeling.predictor import TransactionPredictor


@pytest.fixture(scope="module")
def fitted(synthetic_df):
    ds = prepare_dataset(synthetic_df, test_size=0.2, seed=42)
    model = GatedTextModel().fit(build_features(ds.train), ds.train["minor_category"])
    return ds, model


@pytest.fixture(scope="module")
def predictor(fitted):
    ds, model = fitted
    return TransactionPredictor(
        model=model, minor_to_major=ds.minor_to_major, review=ReviewConfig(), metadata={"model_version": "test"}
    )


def test_probabilities_are_valid(fitted):
    ds, model = fitted
    proba = model.predict_proba(build_features(ds.test))
    assert proba.shape == (len(ds.test), len(model.classes_))
    assert np.allclose(proba.sum(axis=1), 1)


def test_learns_the_synthetic_data(fitted):
    ds, model = fitted
    accuracy = (model.predict(build_features(ds.test)) == ds.test["minor_category"].to_numpy()).mean()
    assert accuracy > 0.9


def test_known_merchant_is_decided_by_text_and_robust(fitted, one_txn):
    """The M3 fix: a clear known name must not be sent to atm by 'inserted chip + round amount'."""
    _, model = fitted
    chip_round = {**one_txn, "merchant_pan_entry_method": "CHIP", "digitalization_type": "none", "amount_value": -40.0}
    feats = build_features(pd.DataFrame([chip_round]))
    assert model.similarity(feats)[0] == pytest.approx(1.0)
    assert model.decided_by_text(feats)[0]
    assert model.predict(feats)[0] == "supermarkets"


def test_unknown_merchant_uses_context(fitted, one_txn):
    _, model = fitted
    feats = build_features(pd.DataFrame([{**one_txn, "title": "ZZQX QWVB"}]))
    assert model.similarity(feats)[0] < 0.4
    assert not model.decided_by_text(feats)[0]


def test_predictor_refund_rule(predictor, one_txn):
    result = predictor.predict(pd.DataFrame([{**one_txn, "amount_value": 15.0}]))[0]
    assert result["minor_category"] == "refund"
    assert result["major_category"] is None
    assert not result["needs_review"]


def test_predictor_spending(predictor, one_txn):
    result = predictor.predict(pd.DataFrame([one_txn]), explain=True)[0]
    assert result["minor_category"] == "supermarkets"
    assert result["major_category"] == "groceries"
    assert 0 <= result["confidence"] <= 1
    assert result["decided_by"] == "merchant name"
    assert result["explanation"]["top_factors"]


def test_unknown_merchant_is_sent_to_review(predictor, one_txn):
    result = predictor.predict(pd.DataFrame([{**one_txn, "title": "ZZQX QWVB"}]))[0]
    assert result["needs_review"]
    assert "unknown merchant" in result["review_reasons"]


def test_mixed_batch_keeps_order(predictor, one_txn):
    rows = pd.DataFrame([one_txn, {**one_txn, "amount_value": 9.0}, {**one_txn, "title": "WINAMAX"}])
    results = predictor.predict(rows)
    assert [r["minor_category"] for r in results] == ["supermarkets", "refund", "betting"]


def test_save_and_load(predictor, tmp_path, one_txn):
    predictor.save(tmp_path)
    loaded = TransactionPredictor.load(tmp_path)
    assert loaded.predict(pd.DataFrame([one_txn])) == predictor.predict(pd.DataFrame([one_txn]))


def test_load_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the training pipeline"):
        TransactionPredictor.load(tmp_path)
