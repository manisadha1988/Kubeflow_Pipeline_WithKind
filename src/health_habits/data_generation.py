"""Synthetic dataset generator for food and exercise habits.

Health status comes from a transparent rule (`_health_signal`) plus random
noise. Realistic data-entry problems (messy text, missing values, impossible
ages, duplicate rows) are then injected so the cleaning step has real work to
do. The rule is documented here so anyone can see how the labels were built.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from health_habits.catalog import Catalog
from health_habits.config import DataGenerationConfig
from health_habits.features import diet_score
from health_habits.schema import (
    AGE,
    AFTERNOON_FOOD,
    BMI,
    DINNER_FOOD,
    EXERCISE_HABIT,
    MEAL_COLUMNS,
    MORNING_FOOD,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RECORD_ID,
    SLEEP_HOURS,
    TARGET,
)

logger = logging.getLogger(__name__)

BAD_AGE_VALUES = [-3, 0, 150, 999]


def generate_raw_dataset(cfg: DataGenerationConfig, catalog: Catalog, seed: int) -> pd.DataFrame:
    """Create `cfg.n_records` raw rows, including duplicates and entry errors."""
    rng = np.random.default_rng(seed)
    n_duplicates = int(round(cfg.n_records * cfg.dirty_rate / 3))
    clean = _generate_clean_records(cfg.n_records - n_duplicates, catalog, cfg.label_noise_sd, rng)
    duplicates = clean.sample(n=n_duplicates, replace=True, random_state=seed)

    raw = pd.concat([clean, duplicates], ignore_index=True)
    raw = _inject_entry_errors(raw, cfg.dirty_rate, rng)
    logger.info("Generated %d raw records (%d duplicates)", len(raw), n_duplicates)
    return raw.sample(frac=1, random_state=seed).reset_index(drop=True)


def _generate_clean_records(
    n: int, catalog: Catalog, label_noise_sd: float, rng: np.random.Generator
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            RECORD_ID: [f"P{i:06d}" for i in range(1, n + 1)],
            AGE: rng.integers(18, 81, n),
            BMI: np.clip(rng.normal(25.5, 4.5, n), 15, 45).round(1),
            SLEEP_HOURS: np.clip(rng.normal(7.0, 1.2, n), 3, 11).round(1),
            MORNING_FOOD: rng.choice(catalog.foods("morning"), n),
            AFTERNOON_FOOD: rng.choice(catalog.foods("afternoon"), n),
            DINNER_FOOD: rng.choice(catalog.foods("dinner"), n),
            EXERCISE_HABIT: rng.choice(catalog.exercise_habits(), n),
        }
    )
    noisy_signal = _health_signal(df, catalog) + rng.normal(0, label_noise_sd, n)
    df[TARGET] = np.where(noisy_signal > 0, POSITIVE_LABEL, NEGATIVE_LABEL)
    return df


def _health_signal(df: pd.DataFrame, catalog: Catalog) -> np.ndarray:
    """Latent health score: positive leans 'good', negative leans 'bad'.

    Components:
      * diet (weight 1.2): average meal score, from the catalog
      * exercise (weight 0.9): exercise score, from the catalog
      * BMI band: healthy range helps; underweight and obese hurt
      * sleep: 7 to 8.5 hours helps; under 6 or over 9.5 hurts
      * age: a mild penalty for older ages
    """
    diet = diet_score(df, catalog)
    exercise = df[EXERCISE_HABIT].map(catalog.exercise_score)
    bmi = df[BMI]
    sleep = df[SLEEP_HOURS]
    age = df[AGE]

    bmi_effect = np.select([bmi < 18.5, bmi < 25, bmi < 30], [-0.6, 0.3, -0.4], default=-1.2)
    sleep_effect = np.select([sleep < 6, sleep <= 8.5, sleep > 9.5], [-0.8, 0.5, -0.3], default=0.1)
    age_effect = -0.6 * (age - 40) / 40

    signal = 1.2 * diet + 0.9 * exercise + bmi_effect + sleep_effect + age_effect
    return signal.to_numpy(dtype=float)


def _inject_entry_errors(df: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    text_columns = [*MEAL_COLUMNS, TARGET]

    # 1) Messy casing and stray whitespace on meal or label text
    for row in _sample_rows(n, rate, rng):
        column = rng.choice(text_columns)
        col_idx = df.columns.get_loc(column)
        df.iat[row, col_idx] = _messy_text(df.iat[row, col_idx], rng)

    # 2) Missing meal entries
    for row in _sample_rows(n, rate / 2, rng):
        df.iat[row, df.columns.get_loc(rng.choice(MEAL_COLUMNS))] = np.nan

    # 3) Impossible ages
    for row in _sample_rows(n, rate / 3, rng):
        df.iat[row, df.columns.get_loc(AGE)] = rng.choice(BAD_AGE_VALUES)

    # 4) Missing health label
    for row in _sample_rows(n, rate / 6, rng):
        df.iat[row, df.columns.get_loc(TARGET)] = np.nan

    return df


def _sample_rows(n: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    size = int(round(n * fraction))
    return rng.choice(n, size=size, replace=False)


def _messy_text(value: object, rng: np.random.Generator) -> object:
    if not isinstance(value, str):
        return value
    text = value.replace("_", " ")
    style = rng.integers(3)
    if style == 0:
        return text.title()  # "Oatmeal With Fruit"
    if style == 1:
        return f"  {text.upper()}  "  # "  OATMEAL WITH FRUIT  "
    return f"{text} "  # trailing space
