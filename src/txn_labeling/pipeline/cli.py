"""Command line entry point.

uv run txn-pipeline run                      # prepare -> train -> evaluate (gate) -> promote (+ MLflow)
uv run txn-pipeline run --no-tracking
uv run txn-pipeline prepare|train|evaluate|promote --run-id <id>   # one step on an existing run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from txn_labeling.config import load_config
from txn_labeling.logging_utils import setup_logging
from txn_labeling.pipeline import steps

logger = logging.getLogger("txn_labeling.pipeline")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="txn-pipeline", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["run", "prepare", "train", "evaluate", "promote"])
    parser.add_argument("--config", help="YAML config (default: $TXN_CONFIG or conf/config.yaml)")
    parser.add_argument("--run-id", help="run directory name (default: new timestamped run)")
    parser.add_argument("--no-tracking", action="store_true", help="disable MLflow tracking")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    setup_logging()
    config = load_config(args.config, {"tracking.enabled": False} if args.no_tracking else None)
    ctx = steps.RunContext.new(config, args.run_id)
    logger.info("run %s (%s)", ctx.run_id, args.command)

    if args.command != "run":
        result = getattr(steps, args.command)(ctx)
        if isinstance(result, dict):
            print(json.dumps(result, indent=2, default=str))
        return 0

    steps.prepare(ctx)
    steps.train(ctx)
    predictor, exit_code = None, 0
    try:
        metrics = steps.evaluate(ctx)
        predictor = steps.promote(ctx)
    except steps.QualityGateError as exc:
        logger.error("%s", exc)
        metrics = json.loads(ctx.path("metrics.json").read_text(encoding="utf-8"))["metrics"]
        exit_code = 1
    if config.tracking.enabled:
        from txn_labeling.pipeline.tracking import log_run  # MLflow is a dev dependency, imported lazily

        log_run(config, ctx.run_dir, predictor, metrics)
    print(json.dumps({"run_id": ctx.run_id, "gate_passed": exit_code == 0, "metrics": metrics}, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
