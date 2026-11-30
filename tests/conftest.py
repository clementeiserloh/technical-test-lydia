"""Shared fixtures. Tests run on a small synthetic dataset (the real one is not versioned), so CI needs no data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from txn_labeling.config import ROOT, load_config

# class -> (major, merchant names, amount range, entry method, round amounts)
SYNTHETIC_CLASSES = {
    "supermarkets": ("groceries", ["CARREFOUR CITY", "MONOPRIX", "INTERMARCHE", "LIDL"], (5, 80), "CHIP_CONTACTLESS"),
    "restaurants": (
        "restaurants_bars_cafes",
        ["MC DONALDS", "BURGER KING", "PIZZA HUT", "SUSHI SHOP"],
        (8, 40),
        "CHIP_CONTACTLESS",
    ),
    "multimedia": ("entertainment", ["NETFLIX.COM", "SPOTIFY", "APPLE.COM/BILL", "DEEZER"], (5, 15), "CARD_ON_FILE"),
    "betting": ("entertainment", ["WINAMAX", "BETCLIC", "PMU", "UNIBET"], (10, 50), "MANUAL"),
    "atm": ("finance", ["RETRAIT DAB", "LA BANQUE POSTALE", "CASH SERVICES"], (20, 200), "CHIP"),
    "tolls_gas_stations": ("transportation", ["TOTAL", "SHELL", "ESSO", "APRR"], (20, 90), "CHIP_CONTACTLESS"),
    "transport_means": ("transportation", ["UBER", "SERVICE NAVIGO", "BOLT", "RATP"], (2, 30), "MANUAL"),
    "travel_means": ("travel", ["SNCF", "AIR FRANCE", "EASYJET", "FLIXBUS"], (30, 200), "MANUAL"),
    "pharmacies": ("self_care", ["PHARMACIE CENTRALE", "PHIE DU MARCHE", "PHARMA PLUS"], (5, 40), "CHIP_CONTACTLESS"),
    "hairdresser": ("self_care", ["BARBER SHOP", "COIFFURE LEA", "SALON BEAUTE"], (15, 60), "CHIP_CONTACTLESS"),
    "others_shopping": ("shopping", ["AMAZON EU", "FNAC", "DECATHLON", "ZARA"], (10, 120), "CARD_ON_FILE"),
}


def make_synthetic_dataset(n_per_merchant: int = 25, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for minor, (major, merchants, (lo, hi), entry) in SYNTHETIC_CLASSES.items():
        for merchant in merchants:
            for _ in range(n_per_merchant):
                amount = (
                    float(rng.integers(lo // 10 + 1, hi // 10 + 2) * 10)
                    if minor == "atm"
                    else round(float(rng.uniform(lo, hi)), 2)
                )
                rows.append(
                    {
                        "title": merchant if not merchant.startswith("RETRAIT") else "RETRAIT DAB",
                        "merchant_name": "" if merchant == "RETRAIT DAB" else merchant,
                        "amount_value": -amount,
                        "merchant_pan_entry_method": entry,
                        "digitalization_type": rng.choice(["apple_pay", "none", "google_pay"])
                        if minor != "atm"
                        else "none",
                        "pfm_recurring_frequency": "monthly" if minor == "multimedia" and rng.random() < 0.3 else "",
                        "minor_category": minor,
                        "major_category": major,
                    }
                )
    # a few refunds (positive amounts, no major category)
    for merchant in ["CARREFOUR CITY", "NETFLIX.COM", "SNCF", "AMAZON EU", "UBER"]:
        for _ in range(4):
            rows.append(
                {
                    "title": merchant,
                    "merchant_name": merchant,
                    "amount_value": round(float(rng.uniform(5, 50)), 2),
                    "merchant_pan_entry_method": "CHIP_CONTACTLESS",
                    "digitalization_type": "none",
                    "pfm_recurring_frequency": "",
                    "minor_category": "refund",
                    "major_category": "",
                }
            )
    df = pd.DataFrame(rows)
    n = len(df)
    df.insert(0, "transaction_id", [str(10_000_000 + i) for i in range(n)])
    df.insert(1, "ref_id", [f"{i:016x}" for i in range(n)])
    df["created_at"] = pd.Timestamp("2026-03-15", tz="UTC") + pd.to_timedelta(
        rng.integers(0, 80 * 24 * 3600, n), unit="s"
    )
    df["created_at"] = df["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["member_id"] = [str(x) for x in rng.integers(10_000_000, 99_999_999, n)]
    df["member_name"] = "Synthetic Member"
    df["amount_currency"] = "EUR"
    df["status"] = np.where(df["amount_value"] > 0, "refunded", "completed")
    # 10 exact duplicates with a new transaction_id (as in the real data)
    dups = df.sample(10, random_state=seed).assign(transaction_id=lambda d: d["transaction_id"] + "9")
    return pd.concat([df, dups], ignore_index=True)


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic_dataset()


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory, synthetic_df) -> Path:
    path = tmp_path_factory.mktemp("data") / "synthetic.csv"
    synthetic_df.to_csv(path, index=False)
    return path


@pytest.fixture
def test_config(tmp_path, synthetic_csv):
    """Config pointing to the synthetic CSV and temporary output folders, with tracking disabled."""
    return load_config(
        ROOT / "conf" / "config.yaml",
        {
            "data.raw_path": str(synthetic_csv),
            "paths.artifacts_dir": str(tmp_path / "artifacts"),
            "paths.model_dir": str(tmp_path / "models" / "current"),
            "tracking.enabled": False,
        },
    )


@pytest.fixture
def one_txn() -> dict:
    return {
        "title": "CARREFOUR CITY",
        "amount_value": -23.5,
        "created_at": "2026-06-01T12:30:00Z",
        "merchant_pan_entry_method": "CHIP_CONTACTLESS",
        "digitalization_type": "apple_pay",
        "pfm_recurring_frequency": "",
    }
