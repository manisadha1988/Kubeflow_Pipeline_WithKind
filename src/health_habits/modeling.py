"""Model definitions, preprocessing, hyperparameter trial scoring and evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from health_habits.config import EmbeddingConfig, ModelConfig
from health_habits.embeddings import TextEmbedder
from health_habits.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TEXT_FEATURES
from health_habits.tuning import Trial

# Each factory takes the seed and trial parameters. Parameters override the defaults.
CANDIDATE_FACTORIES: dict[str, Callable[..., ClassifierMixin]] = {
    "logistic_regression": lambda seed, **params: LogisticRegression(
        **{"max_iter": 2000, "class_weight": "balanced", **params}
    ),
    "random_forest": lambda seed, **params: RandomForestClassifier(
        **{"n_estimators": 300, "min_samples_leaf": 3, "random_state": seed, "n_jobs": -1, **params}
    ),
    "gradient_boosting": lambda seed, **params: GradientBoostingClassifier(
        **{"random_state": seed, **params}
    ),
}


@dataclass(frozen=True)
class ModelSelection:
    best_trial: Trial
    best_cv_mean: float
    pipeline: Pipeline  # best trial refitted on the full training set
    results: list[dict]


def build_preprocessor(embedding: EmbeddingConfig, seed: int) -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            (
                "text_embedding",
                TextEmbedder(
                    n_components=embedding.n_components,
                    ngram_range=embedding.ngram_range,
                    random_state=seed,
                ),
                TEXT_FEATURES,
            ),
        ]
    )


def build_pipeline(
    model_name: str, embedding: EmbeddingConfig, seed: int, params: dict[str, Any] | None = None
) -> Pipeline:
    if model_name not in CANDIDATE_FACTORIES:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {sorted(CANDIDATE_FACTORIES)}")
    estimator = CANDIDATE_FACTORIES[model_name](seed, **(params or {}))
    return Pipeline(
        [
            ("preprocess", build_preprocessor(embedding, seed)),
            ("model", estimator),
        ]
    )


def score_trial(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    trial: Trial,
    model_cfg: ModelConfig,
    embedding_cfg: EmbeddingConfig,
    seed: int,
) -> dict:
    """Cross-validate one trial on the training set. The test set is never used here."""
    cv = StratifiedKFold(n_splits=model_cfg.cv_folds, shuffle=True, random_state=seed)
    pipeline = build_pipeline(trial.model, embedding_cfg, seed, trial.params)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=model_cfg.scoring)
    return {
        "model": trial.model,
        "params": trial.params,
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
        "cv_scores": [float(s) for s in scores],
    }


def train_final_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    trial: Trial,
    embedding_cfg: EmbeddingConfig,
    seed: int,
) -> Pipeline:
    return build_pipeline(trial.model, embedding_cfg, seed, trial.params).fit(X_train, y_train)


def select_best_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    trials: Iterable[Trial],
    model_cfg: ModelConfig,
    embedding_cfg: EmbeddingConfig,
    seed: int,
) -> ModelSelection:
    """Score every trial with CV on the training set, then refit the best one."""
    results = [
        score_trial(X_train, y_train, trial, model_cfg, embedding_cfg, seed) for trial in trials
    ]
    if not results:
        raise ValueError("No hyperparameter trials to evaluate")

    best = max(results, key=lambda r: r["cv_mean"])
    best_trial = Trial(model=best["model"], params=best["params"])
    pipeline = train_final_model(X_train, y_train, best_trial, embedding_cfg, seed)
    return ModelSelection(
        best_trial=best_trial,
        best_cv_mean=best["cv_mean"],
        pipeline=pipeline,
        results=results,
    )


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Metrics on the held-out test set. Positive class is 'good' (1)."""
    y_pred = pipeline.predict(X_test)
    y_score = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "confusion_matrix": {
            "labels": ["bad", "good"],
            "matrix": confusion_matrix(y_test, y_pred).tolist(),
        },
        "test_rows": int(len(y_test)),
    }
