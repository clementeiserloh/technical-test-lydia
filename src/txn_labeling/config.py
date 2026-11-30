"""Typed configuration loaded from conf/config.yaml.

Errors are raised at load time (missing keys, unknown keys, out-of-range values) rather than after an expensive run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "conf" / "config.yaml"


class ConfigError(ValueError):
    """Invalid configuration."""


@dataclass(frozen=True)
class DataConfig:
    raw_path: str
    test_size: float = 0.2
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.test_size < 1:
            raise ConfigError(f"data.test_size must be in ]0, 1[, got {self.test_size}")


@dataclass(frozen=True)
class ModelConfig:
    C: float = 10.0  # noqa: N815 - name of the scikit-learn hyperparameter
    tau: float = 0.6
    sim: float = 0.4

    def __post_init__(self) -> None:
        if self.C <= 0:
            raise ConfigError("model.C must be > 0")
        for name in ("tau", "sim"):
            if not 0 <= getattr(self, name) <= 1:
                raise ConfigError(f"model.{name} must be in [0, 1]")


@dataclass(frozen=True)
class ReviewConfig:
    min_confidence: float = 0.5
    min_similarity: float = 0.4


@dataclass(frozen=True)
class QualityGateConfig:
    min_macro_f1: float
    min_accuracy: float
    min_atm_recall: float
    max_stress_to_atm: float


@dataclass(frozen=True)
class TrainingConfig:
    refit_on_all_data: bool = True


@dataclass(frozen=True)
class PathsConfig:
    artifacts_dir: str = "artifacts"
    model_dir: str = "models/current"


@dataclass(frozen=True)
class TrackingConfig:
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "txn-labeling"
    registered_model: str = "txn-labeling-m3"


@dataclass(frozen=True)
class Config:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    quality_gate: QualityGateConfig = field(
        default_factory=lambda: QualityGateConfig(0.88, 0.92, 0.95, 0.05),
    )
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def resolve(self, relative: str) -> Path:
        """Resolve a path of the config relative to the repository root."""
        path = Path(relative)
        return path if path.is_absolute() else ROOT / path

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    return obj


def _build(cls: Any, values: dict[str, Any], section: str) -> Any:
    if not isinstance(values, dict):
        raise ConfigError(f"section '{section}' must be a mapping")
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{section}': {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name not in values:
            continue
        value = values[name]
        sub = f.type if isinstance(f.type, type) else globals().get(str(f.type))
        kwargs[name] = _build(sub, value, f"{section}.{name}") if sub is not None and is_dataclass(sub) else value
    try:
        return cls(**kwargs)
    except TypeError as exc:  # missing required key
        raise ConfigError(f"invalid section '{section}': {exc}") from exc


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load the YAML config (default: $TXN_CONFIG or conf/config.yaml), apply overrides, validate."""
    path = Path(path or os.environ.get("TXN_CONFIG") or DEFAULT_CONFIG)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return _build(Config, raw, "config")
