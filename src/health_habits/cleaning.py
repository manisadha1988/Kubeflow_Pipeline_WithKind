"""Data cleaning: normalise text, enforce valid ranges, remove duplicates.

Cleaning is row-wise and stateless. Missing numeric values are left as NaN on
purpose: they are imputed inside the model pipeline using training data only.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from health_habits.config import CleaningConfig
from health_habits.schema import (
    AGE,
    BMI,
    EXERCISE_HABIT,
    MEAL_COLUMNS,
    RAW_COLUMNS,
    RECORD_ID,
    SLEEP_HOURS,
    TARGET,
    UNKNOWN,
    VALID_LABELS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleaningReport:
    input_rows: int
    dropped_invalid_label: int
    dropped_duplicates: int
    output_rows: int
    out_of_range_values: dict[str, int]
    missing_meal_values_filled: int

    def as_dict(self) -> dict:
        return asdict(self)


def clean_raw_dataset(raw: pd.DataFrame, cfg: CleaningConfig) -> tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned copy of `raw` and a report of what changed."""
    _require_columns(raw, RAW_COLUMNS)
    input_rows = len(raw)

    df = _normalise_text_columns(raw)
    df, dropped_label = _keep_valid_labels(df)
    df, dropped_dupes = _drop_duplicate_records(df)
    df = _coerce_numeric_columns(df)
    out_of_range = _null_out_of_range(df, cfg)

    missing_meals = int(df[MEAL_COLUMNS].isna().sum().sum())
    for column in [*MEAL_COLUMNS, EXERCISE_HABIT]:
        df[column] = df[column].astype(object).fillna(UNKNOWN)
    df = df.reset_index(drop=True)

    report = CleaningReport(
        input_rows=input_rows,
        dropped_invalid_label=dropped_label,
        dropped_duplicates=dropped_dupes,
        output_rows=len(df),
        out_of_range_values=out_of_range,
        missing_meal_values_filled=missing_meals,
    )
    logger.info("Cleaning complete: %s", report)
    return df, report


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def _normalise_token(value: object) -> object:
    """'  Oatmeal With Fruit ' -> 'oatmeal_with_fruit'. Missing stays missing."""
    if pd.isna(value):
        return np.nan
    token = re.sub(r"\s+", "_", str(value).strip().lower())
    return token or np.nan


def _normalise_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in [*MEAL_COLUMNS, EXERCISE_HABIT, TARGET]:
        df[column] = df[column].map(_normalise_token)
    return df


def _keep_valid_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    valid = df[TARGET].isin(VALID_LABELS)
    return df.loc[valid].copy(), int((~valid).sum())


def _drop_duplicate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    deduped = df.drop_duplicates(subset=[RECORD_ID], keep="first")
    return deduped, len(df) - len(deduped)


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in [AGE, BMI, SLEEP_HOURS]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _null_out_of_range(df: pd.DataFrame, cfg: CleaningConfig) -> dict[str, int]:
    ranges = {
        AGE: cfg.age_range,
        BMI: cfg.bmi_range,
        SLEEP_HOURS: cfg.sleep_hours_range,
    }
    counts: dict[str, int] = {}
    for column, (low, high) in ranges.items():
        bad = df[column].notna() & ~df[column].between(low, high)
        counts[column] = int(bad.sum())
        df.loc[bad, column] = np.nan
    return counts
