import json

import pytest

from txn_labeling.config import load_config
from txn_labeling.evaluation import check_quality_gate
from txn_labeling.pipeline import cli, steps
from txn_labeling.predictor import TransactionPredictor


def test_full_pipeline_on_synthetic_data(test_config):
    ctx = steps.RunContext.new(test_config, "test-run")
    manifest = steps.prepare(ctx)
    assert manifest["n_duplicates_removed"] == 10
    assert len(manifest["sha256"]) == 64
    steps.train(ctx)
    metrics = steps.evaluate(ctx)
    assert metrics["macro_f1"] > 0.9
    assert metrics["stress_to_atm"] <= 0.05
    predictor = steps.promote(ctx)

    model_dir = test_config.resolve(test_config.paths.model_dir)
    loaded = TransactionPredictor.load(model_dir)
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["data_sha256"] == manifest["sha256"]
    assert meta["fitted_on_transactions"] == manifest["n_train"] + manifest["n_test"]  # refit on all data
    assert loaded.metadata["model_version"] == predictor.metadata["model_version"]


def test_quality_gate_blocks_promotion(test_config, synthetic_csv, tmp_path):
    strict = load_config(
        None,
        {
            "data.raw_path": str(synthetic_csv),
            "paths.artifacts_dir": str(tmp_path / "artifacts"),
            "paths.model_dir": str(tmp_path / "models" / "current"),
            "tracking.enabled": False,
            "quality_gate.min_macro_f1": 1.01,  # impossible
        },
    )
    ctx = steps.RunContext.new(strict, "gate-run")
    steps.prepare(ctx)
    steps.train(ctx)
    with pytest.raises(steps.QualityGateError, match="macro_f1"):
        steps.evaluate(ctx)
    with pytest.raises(steps.QualityGateError):
        steps.promote(ctx)
    assert not (tmp_path / "models" / "current").exists()


def test_gate_treats_missing_metric_as_failure(test_config):
    result = check_quality_gate(
        {"macro_f1": 0.99, "accuracy": 0.99, "atm_recall": float("nan"), "stress_to_atm": 0.0}, test_config.quality_gate
    )
    assert not result.passed
    assert "atm_recall" in result.failures[0]


def test_cli_run(monkeypatch, tmp_path, synthetic_csv, capsys):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
data: {{raw_path: "{synthetic_csv.as_posix()}"}}
paths: {{artifacts_dir: "{(tmp_path / "artifacts").as_posix()}", model_dir: "{(tmp_path / "model").as_posix()}"}}
quality_gate: {{min_macro_f1: 0.8, min_accuracy: 0.8, min_atm_recall: 0.8, max_stress_to_atm: 0.1}}
tracking: {{enabled: false}}
""",
        encoding="utf-8",
    )
    assert cli.main(["run", "--config", str(config), "--run-id", "cli"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gate_passed"]
    assert (tmp_path / "model" / "predictor.joblib").exists()
