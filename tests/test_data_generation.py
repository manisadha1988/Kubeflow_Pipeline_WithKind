import numpy as np

from health_habits.data_generation import generate_raw_dataset
from health_habits.schema import MEAL_COLUMNS, RAW_COLUMNS, RECORD_ID


def test_generates_exact_record_count_and_schema(small_config, catalog):
    cfg = small_config.data_generation
    raw = generate_raw_dataset(cfg, catalog, seed=1)

    assert len(raw) == cfg.n_records
    assert list(raw.columns) == RAW_COLUMNS


def test_generation_is_reproducible_for_same_seed(small_config, catalog):
    first = generate_raw_dataset(small_config.data_generation, catalog, seed=7)
    second = generate_raw_dataset(small_config.data_generation, catalog, seed=7)
    assert first.equals(second)


def test_dirty_rows_are_injected(small_config, catalog):
    raw = generate_raw_dataset(small_config.data_generation, catalog, seed=3)

    assert raw[MEAL_COLUMNS].isna().any().any()
    assert raw[RECORD_ID].duplicated().any()


def test_clean_rows_have_valid_labels_only(small_config, catalog):
    raw = generate_raw_dataset(small_config.data_generation, catalog, seed=5)
    labels = raw["health_status"].dropna().str.strip().str.lower()
    assert set(labels.unique()) <= {"good", "bad"}
    assert np.isclose(labels.eq("good").mean(), 0.5, atol=0.15)  # roughly balanced classes
