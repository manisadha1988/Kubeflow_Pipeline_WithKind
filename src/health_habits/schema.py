"""Dataset schema: the single source of truth for column names and labels.

Every other module imports column names from here, so renaming a column is a
one-line change.
"""

from __future__ import annotations

# Identifiers and raw inputs
RECORD_ID = "record_id"
AGE = "age"
BMI = "bmi"
SLEEP_HOURS = "sleep_hours"
MORNING_FOOD = "morning_food"
AFTERNOON_FOOD = "afternoon_food"
DINNER_FOOD = "dinner_food"
EXERCISE_HABIT = "exercise_habit"

# Target
TARGET = "health_status"
POSITIVE_LABEL = "good"
NEGATIVE_LABEL = "bad"
VALID_LABELS = (NEGATIVE_LABEL, POSITIVE_LABEL)

# Meal slot name -> column name
MEAL_SLOTS: dict[str, str] = {
    "morning": MORNING_FOOD,
    "afternoon": AFTERNOON_FOOD,
    "dinner": DINNER_FOOD,
}
MEAL_COLUMNS: list[str] = list(MEAL_SLOTS.values())

RAW_COLUMNS: list[str] = [
    RECORD_ID,
    AGE,
    BMI,
    SLEEP_HOURS,
    *MEAL_COLUMNS,
    EXERCISE_HABIT,
    TARGET,
]

# Features created by feature engineering (see features.py)
DIET_SCORE = "diet_score"
EXERCISE_SCORE = "exercise_score"
SKIPPED_MEALS = "skipped_meals"
BMI_CATEGORY = "bmi_category"

# Feature groups used by the model (see modeling.py)
NUMERIC_FEATURES: list[str] = [AGE, BMI, SLEEP_HOURS, DIET_SCORE, EXERCISE_SCORE, SKIPPED_MEALS]
CATEGORICAL_FEATURES: list[str] = [BMI_CATEGORY, EXERCISE_HABIT]
TEXT_FEATURES: list[str] = list(MEAL_COLUMNS)
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + TEXT_FEATURES

# Placeholder for missing categorical values
UNKNOWN = "unknown"
SKIPPED_MEAL = "skipped_meal"
