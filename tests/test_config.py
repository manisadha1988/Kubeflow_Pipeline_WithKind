from dataclasses import replace

import pytest

from health_habits.config import load_config, validate_config


def test_default_config_loads_and_is_valid():
    config = load_config()
    assert config.data_generation.n_records == 5000
    assert config.model.candidates
    assert config.paths.raw_data.is_absolute()


def test_invalid_test_size_is_rejected():
    config = load_config()
    with pytest.raises(ValueError, match="test_size"):
        validate_config(replace(config, split=replace(config.split, test_size=1.5)))
