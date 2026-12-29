"""Typed configuration loaded from configs/config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    catalog: Path
    raw_data: Path
    processed_data: Path
    artifacts_dir: Path

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "models" / "health_model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"


@dataclass(frozen=True)
class DataGenerationConfig:
    n_records: int
    dirty_rate: float
    label_noise_sd: float


@dataclass(frozen=True)
class CleaningConfig:
    age_range: tuple[float, float]
    bmi_range: tuple[float, float]
    sleep_hours_range: tuple[float, float]


@dataclass(frozen=True)
class SplitConfig:
    test_size: float


@dataclass(frozen=True)
class EmbeddingConfig:
    n_components: int
    ngram_range: tuple[int, int]


@dataclass(frozen=True)
class ModelConfig:
    cv_folds: int
    scoring: str
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class TuningConfig:
    grids: dict[str, dict[str, list[Any]]]  # model -> parameter -> values to try


@dataclass(frozen=True)
class AppConfig:
    random_seed: int
    paths: PathsConfig
    data_generation: DataGenerationConfig
    cleaning: CleaningConfig
    split: SplitConfig
    embedding: EmbeddingConfig
    model: ModelConfig
    tuning: TuningConfig


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _pair(values: list[Any]) -> tuple[Any, Any]:
    if len(values) != 2:
        raise ValueError(f"Expected a [min, max] pair, got {values!r}")
    return values[0], values[1]


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate the YAML configuration."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    paths = raw["paths"]
    cleaning = raw["cleaning"]
    embedding = raw["embedding"]
    model = raw["model"]
    grids = ((raw.get("tuning") or {}).get("grids")) or {}

    config = AppConfig(
        random_seed=int(raw["project"]["random_seed"]),
        paths=PathsConfig(
            catalog=_resolve(paths["catalog"]),
            raw_data=_resolve(paths["raw_data"]),
            processed_data=_resolve(paths["processed_data"]),
            artifacts_dir=_resolve(paths["artifacts_dir"]),
        ),
        data_generation=DataGenerationConfig(**raw["data_generation"]),
        cleaning=CleaningConfig(
            age_range=_pair(cleaning["age_range"]),
            bmi_range=_pair(cleaning["bmi_range"]),
            sleep_hours_range=_pair(cleaning["sleep_hours_range"]),
        ),
        split=SplitConfig(**raw["split"]),
        embedding=EmbeddingConfig(
            n_components=int(embedding["n_components"]),
            ngram_range=tuple(embedding["ngram_range"]),
        ),
        model=ModelConfig(
            cv_folds=int(model["cv_folds"]),
            scoring=str(model["scoring"]),
            candidates=tuple(model["candidates"]),
        ),
        tuning=TuningConfig(
            grids={
                name: {param: list(values) for param, values in params.items()}
                for name, params in grids.items()
            }
        ),
    )
    validate_config(config)
    return config


def validate_config(config: AppConfig) -> None:
    """Fail fast on values that would produce a meaningless run."""
    if not 0 < config.split.test_size < 1:
        raise ValueError("split.test_size must be between 0 and 1")
    if config.data_generation.n_records < 50:
        raise ValueError("data_generation.n_records must be at least 50")
    if not 0 <= config.data_generation.dirty_rate <= 0.5:
        raise ValueError("data_generation.dirty_rate must be between 0 and 0.5")
    if config.model.cv_folds < 2:
        raise ValueError("model.cv_folds must be at least 2")
    if not config.model.candidates:
        raise ValueError("model.candidates must list at least one model")
    if config.embedding.n_components < 1:
        raise ValueError("embedding.n_components must be at least 1")
    for model_name, params in config.tuning.grids.items():
        for param, values in params.items():
            if not values:
                raise ValueError(f"tuning.grids.{model_name}.{param} must list at least one value")
