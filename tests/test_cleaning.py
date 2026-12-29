import numpy as np
import pandas as pd
import pytest

from health_habits.cleaning import clean_raw_dataset
from health_habits.config import CleaningConfig
from health_habits.schema import RAW_COLUMNS

CFG = CleaningConfig(age_range=(18, 90), bmi_range=(12, 60), sleep_hours_range=(0, 16))


def _row(**overrides):
    row = {
        "record_id": "P1",
        "age": 30,
        "bmi": 24.0,
        "sleep_hours": 7.5,
        "morning_food": "oatmeal_with_fruit",
        "afternoon_food": "dal_rice_and_vegetables",
        "dinner_food": "dal_and_salad",
        "exercise_habit": "running",
        "health_status": "good",
    }
    row.update(overrides)
    return row


def _frame(*rows):
    return pd.DataFrame(list(rows), columns=RAW_COLUMNS)


def test_normalises_messy_text():
    raw = _frame(_row(morning_food="  Oatmeal With Fruit ", health_status=" GOOD "))
    clean, _ = clean_raw_dataset(raw, CFG)
    assert clean.loc[0, "morning_food"] == "oatmeal_with_fruit"
    assert clean.loc[0, "health_status"] == "good"


def test_drops_rows_with_missing_or_invalid_label():
    raw = _frame(
        _row(record_id="P1"),
        _row(record_id="P2", health_status=np.nan),
        _row(record_id="P3", health_status="fair"),
    )
    clean, report = clean_raw_dataset(raw, CFG)
    assert list(clean["record_id"]) == ["P1"]
    assert report.dropped_invalid_label == 2


def test_removes_duplicate_records_keeping_first():
    raw = _frame(_row(record_id="P1", age=30), _row(record_id="P1", age=31))
    clean, report = clean_raw_dataset(raw, CFG)
    assert len(clean) == 1
    assert report.dropped_duplicates == 1


@pytest.mark.parametrize("bad_age", [-3, 0, 150, 999])
def test_impossible_ages_become_missing(bad_age):
    clean, report = clean_raw_dataset(_frame(_row(age=bad_age)), CFG)
    assert np.isnan(clean.loc[0, "age"])
    assert report.out_of_range_values["age"] == 1


def test_missing_meals_are_filled_with_unknown():
    clean, report = clean_raw_dataset(_frame(_row(dinner_food=np.nan)), CFG)
    assert clean.loc[0, "dinner_food"] == "unknown"
    assert report.missing_meal_values_filled == 1


def test_missing_numeric_values_are_kept_for_pipeline_imputation():
    clean, _ = clean_raw_dataset(_frame(_row(bmi=np.nan)), CFG)
    assert np.isnan(clean.loc[0, "bmi"])


def test_missing_required_column_raises():
    raw = _frame(_row()).drop(columns=["age"])
    with pytest.raises(ValueError, match="missing required columns"):
        clean_raw_dataset(raw, CFG)
