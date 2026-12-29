"""Shared fixtures. Tests never touch the real data or artifact folders."""

from __future__ import annotations

from dataclasses import replace

import pytest

from health_habits.catalog import Catalog
from health_habits.config import AppConfig, load_config


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.from_yaml(load_config().paths.catalog)


@pytest.fixture
def small_config(tmp_path) -> AppConfig:
    """Real configuration, but with a small dataset and cheap models, writing into tmp_path."""
    base = load_config()
    return replace(
        base,
        paths=replace(
            base.paths,
            raw_data=tmp_path / "raw.csv",
            processed_data=tmp_path / "clean.csv",
            artifacts_dir=tmp_path / "artifacts",
        ),
        data_generation=replace(base.data_generation, n_records=600),
        model=replace(base.model, cv_folds=2, candidates=("logistic_regression",)),
        tuning=replace(base.tuning, grids={"logistic_regression": {"C": [0.1, 1.0]}}),
    )
