"""Train/test splitting with stratification on the target."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from health_habits.schema import FEATURE_COLUMNS, POSITIVE_LABEL, TARGET


def encode_target(labels: pd.Series) -> pd.Series:
    """'good' -> 1, 'bad' -> 0."""
    return (labels == POSITIVE_LABEL).astype(int)


def split_frame(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified row split. Returns train_df and test_df, both keeping the target column.

    Used by the Kubeflow pipeline, where each step exchanges whole tables.
    """
    target = encode_target(df[TARGET])
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=target,
        random_state=seed,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def split_train_test(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split. Returns X_train, X_test, y_train, y_test."""
    train_df, test_df = split_frame(df, test_size=test_size, seed=seed)
    return (
        train_df[FEATURE_COLUMNS],
        test_df[FEATURE_COLUMNS],
        encode_target(train_df[TARGET]),
        encode_target(test_df[TARGET]),
    )
