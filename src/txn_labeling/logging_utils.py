"""Logging setup. Rule: log step names, sizes, durations and aggregated metrics, never transaction rows or PII."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT)


@contextmanager
def log_step(logger: logging.Logger, name: str) -> Generator[None]:
    """Log start, end and duration of a pipeline step; errors are logged and re-raised, never hidden."""
    start = time.perf_counter()
    logger.info("step %s: start", name)
    try:
        yield
    except Exception:
        logger.exception("step %s: failed after %.1fs", name, time.perf_counter() - start)
        raise
    logger.info("step %s: done in %.1fs", name, time.perf_counter() - start)
