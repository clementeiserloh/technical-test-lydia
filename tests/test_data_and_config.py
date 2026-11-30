import pandas as pd
import pytest

from txn_labeling.config import ROOT, ConfigError, load_config
from txn_labeling.data import load_raw, minor_to_major_mapping, prepare_dataset


def test_default_config_loads():
    config = load_config(ROOT / "conf" / "config.yaml")
    assert config.model.sim == 0.4
    assert config.review.min_confidence == 0.5
    assert config.quality_gate.min_macro_f1 > 0


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"data.test_size": 1.5}, "test_size"),
        ({"model.tau": 2}, "tau"),
        ({"model.unknown_key": 1}, "unknown key"),
    ],
)
def test_invalid_config_fails_at_load_time(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(ROOT / "conf" / "config.yaml", override)


def test_prepare_dataset(synthetic_df):
    ds = prepare_dataset(synthetic_df, test_size=0.2, seed=42)
    assert ds.n_duplicates == 10
    assert ds.n_refunds == 20
    assert "refund" not in set(ds.train["minor_category"]) | set(ds.test["minor_category"])
    assert set(ds.train.index).isdisjoint(ds.test.index)
    # stratified: every class in both splits
    assert set(ds.train["minor_category"]) == set(ds.test["minor_category"])


def test_minor_to_major_is_a_function(synthetic_df):
    mapping = minor_to_major_mapping(synthetic_df)
    assert mapping["refund"] is None
    assert mapping["atm"] == "finance"
    broken = pd.concat([synthetic_df, synthetic_df.head(1).assign(minor_category="atm", major_category="travel")])
    with pytest.raises(ValueError, match="not a function"):
        minor_to_major_mapping(broken)


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset not found"):
        load_raw(tmp_path / "missing.csv")
