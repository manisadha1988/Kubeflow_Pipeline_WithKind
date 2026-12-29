"""Feature engineering.

Everything here is computed row by row from the catalog, so it cannot leak
information between train and test sets. Statistical transforms (imputation,
scaling, one-hot encoding, text embeddings) are fitted later, inside the
model pipeline, and only ever see training data.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from health_habits.catalog import Catalog
from health_habits.schema import (
    BMI,
    BMI_CATEGORY,
    DIET_SCORE,
    EXERCISE_HABIT,
    EXERCISE_SCORE,
    MEAL_COLUMNS,
    MEAL_SLOTS,
    SKIPPED_MEAL,
    SKIPPED_MEALS,
    UNKNOWN,
)

BMI_BINS = [0, 18.5, 25, 30, np.inf]
BMI_LABELS = ["underweight", "healthy_weight", "overweight", "obese"]


def diet_score(df: pd.DataFrame, catalog: Catalog) -> pd.Series:
    """Average catalog score of the morning, afternoon and dinner foods (-1..+1)."""
    meal_scores = [
        df[column].map(partial(catalog.meal_score, slot))
        for slot, column in MEAL_SLOTS.items()
    ]
    return pd.concat(meal_scores, axis=1).mean(axis=1)


def bmi_category(bmi: pd.Series) -> pd.Series:
    """WHO-style BMI band. Missing BMI becomes UNKNOWN."""
    categories = pd.cut(bmi, bins=BMI_BINS, labels=BMI_LABELS, right=False)
    return categories.astype(object).fillna(UNKNOWN).astype(str)


def add_derived_features(df: pd.DataFrame, catalog: Catalog) -> pd.DataFrame:
    """Return a copy of the cleaned data with the engineered feature columns added."""
    out = df.copy()
    out[DIET_SCORE] = diet_score(out, catalog)
    out[EXERCISE_SCORE] = out[EXERCISE_HABIT].map(catalog.exercise_score).astype(float)
    out[SKIPPED_MEALS] = (out[MEAL_COLUMNS] == SKIPPED_MEAL).sum(axis=1)
    out[BMI_CATEGORY] = bmi_category(out[BMI])
    return out
