import logging

import pytest
from fastapi.testclient import TestClient

from txn_labeling.api import app as api_module
from txn_labeling.pipeline import steps


@pytest.fixture(scope="module")
def client(tmp_path_factory, synthetic_csv):
    from txn_labeling.config import load_config

    tmp = tmp_path_factory.mktemp("api")
    config = load_config(
        None,
        {
            "data.raw_path": str(synthetic_csv),
            "paths.artifacts_dir": str(tmp / "artifacts"),
            "paths.model_dir": str(tmp / "model"),
            "tracking.enabled": False,
        },
    )
    ctx = steps.RunContext.new(config, "api")
    steps.prepare(ctx)
    steps.train(ctx)
    steps.evaluate(ctx)
    steps.promote(ctx)
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_DIR", str(tmp / "model"))
    with TestClient(api_module.create_app()) as c:
        yield c
    mp.undo()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"]


def test_model_info(client):
    body = client.get("/model").json()
    assert body["model_version"]
    assert "holdout_metrics" in body
    assert "config" not in body


def test_predict(client, one_txn):
    body = client.post("/predict", json={**one_txn, "transaction_id": "tx-1"}).json()
    assert body["transaction_id"] == "tx-1"
    assert body["minor_category"] == "supermarkets"
    assert body["major_category"] == "groceries"
    assert body["needs_review"] is False
    assert "explanation" not in body


def test_predict_with_explanation(client, one_txn):
    body = client.post("/predict?explain=true", json=one_txn).json()
    assert body["explanation"]["top_factors"][0]["factor"]


def test_refund(client, one_txn):
    body = client.post("/predict", json={**one_txn, "amount_value": 20.0}).json()
    assert body["minor_category"] == "refund"
    assert body["major_category"] is None


def test_title_falls_back_to_merchant_name(client, one_txn):
    payload = {k: v for k, v in one_txn.items() if k != "title"} | {"merchant_name": "WINAMAX"}
    assert client.post("/predict", json=payload).json()["minor_category"] == "betting"


def test_full_dataset_row_is_accepted_and_pii_not_logged(client, one_txn, caplog):
    row = {**one_txn, "member_id": "12345678", "member_name": "Jane Doe", "card_name": "Carte noire", "fees": 0}
    with caplog.at_level(logging.INFO):
        assert client.post("/predict", json=row).status_code == 200
    assert "Jane Doe" not in caplog.text
    assert "12345678" not in caplog.text


@pytest.mark.parametrize(
    "change",
    [
        {"amount_value": "abc"},
        {"created_at": "yesterday"},
        {"amount_currency": "USD"},
        {"title": None},
    ],
)
def test_invalid_payload_returns_422(client, one_txn, change):
    assert client.post("/predict", json={**one_txn, **change}).status_code == 422


def test_service_without_model_returns_503(tmp_path, monkeypatch, one_txn):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(api_module.create_app()) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=one_txn).status_code == 503
