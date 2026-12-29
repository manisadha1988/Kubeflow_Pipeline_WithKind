import numpy as np
import pandas as pd
import pytest

from health_habits.features import add_derived_features, bmi_category, diet_score
from health_habits.schema import (
    BMI_CATEGORY,
    DIET_SCORE,
    EXERCISE_SCORE,
    SKIPPED_MEALS,
)


def _row(**overrides):
    row = {
        "record_id": "P1",
        "age": 30,
        "bmi": 24.0,
        "sleep_hours": 7.5,
        "morning_food": "oatmeal_with_fruit",  # +1
        "afternoon_food": "pizza",  # -1
        "dinner_food": "chapati_with_vegetables",  # 0
        "exercise_habit": "gym",  # +1.0
        "health_status": "good",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_diet_score_is_average_of_meal_scores(catalog):
    assert diet_score(_row(), catalog).iloc[0] == pytest.approx(0.0)


def test_unknown_food_scores_zero(catalog):
    df = _row(morning_food="mystery_food", afternoon_food="mystery_food", dinner_food="mystery_food")
    assert diet_score(df, catalog).iloc[0] == 0.0


def test_derived_features_are_added(catalog):
    out = add_derived_features(_row(dinner_food="skipped_meal"), catalog)
    assert out.loc[0, EXERCISE_SCORE] == 1.0
    assert out.loc[0, SKIPPED_MEALS] == 1
    assert out.loc[0, BMI_CATEGORY] == "healthy_weight"
    assert DIET_SCORE in out.columns


def test_skipped_meal_count_is_zero_when_all_eaten(catalog):
    out = add_derived_features(_row(), catalog)
    assert out.loc[0, SKIPPED_MEALS] == 0


@pytest.mark.parametrize(
    "bmi, expected",
    [(17.0, "underweight"), (18.5, "healthy_weight"), (24.9, "healthy_weight"),
     (25.0, "overweight"), (30.0, "obese"), (np.nan, "unknown")],
)
def test_bmi_category_boundaries(bmi, expected):
    assert bmi_category(pd.Series([bmi])).iloc[0] == expected
