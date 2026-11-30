"""Regression tests on the real dataset: the quality reached in the notebooks must be reproduced by the package.

Skipped when the dataset is absent (it is not versioned), e.g. in CI.
"""

import pytest

from txn_labeling.config import load_config
from txn_labeling.pipeline import steps

pytestmark = pytest.mark.requires_data


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    config = load_config(
        None,
        {
            "paths.artifacts_dir": str(tmp_path_factory.mktemp("artifacts")),
            "paths.model_dir": str(tmp_path_factory.mktemp("model")),
            "tracking.enabled": False,
        },
    )
    if not config.resolve(config.data.raw_path).exists():
        pytest.skip("real dataset not available")
    ctx = steps.RunContext.new(config, "real")
    manifest = steps.prepare(ctx)
    steps.train(ctx)
    return manifest, steps.evaluate(ctx)


def test_dataset_preparation_matches_eda(real_run):
    manifest, _ = real_run
    assert manifest["n_raw"] == 8121
    assert manifest["n_duplicates_removed"] == 120
    assert manifest["n_refunds_rule"] == 120
    assert len(manifest["classes"]) == 11


def test_holdout_scores_match_notebook_04(real_run):
    """Notebook 04: M3 hold-out accuracy 0.938, macro-F1 0.915, stress -> atm 0.4%."""
    _, metrics = real_run
    assert metrics["accuracy"] == pytest.approx(0.938, abs=0.002)
    assert metrics["macro_f1"] == pytest.approx(0.915, abs=0.002)
    assert metrics["stress_to_atm"] <= 0.01
    assert metrics["atm_recall"] >= 0.99
