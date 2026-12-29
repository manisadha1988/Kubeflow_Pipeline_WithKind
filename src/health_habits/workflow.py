"""End-to-end workflows: generate the dataset, then clean, engineer, split, train and evaluate.

Stage order (each stage only sees what it is allowed to see):

    generate -> clean -> engineer features -> split -> [CV + fit on train] -> evaluate on test
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import joblib

from health_habits.catalog import Catalog
from health_habits.cleaning import clean_raw_dataset
from health_habits.config import AppConfig
from health_habits.data_generation import generate_raw_dataset
from health_habits.features import add_derived_features
from health_habits.modeling import evaluate_model, select_best_model
from health_habits.splitting import split_train_test
from health_habits.tuning import build_trials
from health_habits.utils import read_csv, write_csv, write_json

logger = logging.getLogger(__name__)


def generate_dataset(config: AppConfig, force: bool = False) -> None:
    """Write the raw CSV. Skips if it already exists unless `force` is True."""
    if config.paths.raw_data.exists() and not force:
        logger.info("Raw dataset already exists at %s (use --force to regenerate)", config.paths.raw_data)
        return
    catalog = Catalog.from_yaml(config.paths.catalog)
    raw = generate_raw_dataset(config.data_generation, catalog, config.random_seed)
    write_csv(raw, config.paths.raw_data)
    logger.info("Wrote raw dataset: %s (%d rows)", config.paths.raw_data, len(raw))


def train(config: AppConfig) -> dict:
    """Run the full training workflow and write the model and metrics artifacts."""
    catalog = Catalog.from_yaml(config.paths.catalog)

    raw = read_csv(config.paths.raw_data)
    clean, cleaning_report = clean_raw_dataset(raw, config.cleaning)
    write_csv(clean, config.paths.processed_data)

    featured = add_derived_features(clean, catalog)
    X_train, X_test, y_train, y_test = split_train_test(
        featured, test_size=config.split.test_size, seed=config.random_seed
    )
    logger.info("Split: %d train rows, %d test rows", len(X_train), len(X_test))

    trials = build_trials(config.model, config.tuning)
    logger.info("Evaluating %d hyperparameter trials", len(trials))
    selection = select_best_model(
        X_train, y_train, trials, config.model, config.embedding, config.random_seed
    )
    logger.info(
        "Best trial by CV %s: %s %s (%.4f)",
        config.model.scoring,
        selection.best_trial.model,
        selection.best_trial.params,
        selection.best_cv_mean,
    )

    test_metrics = evaluate_model(selection.pipeline, X_test, y_test)
    logger.info("Test metrics: %s", {k: v for k, v in test_metrics.items() if k != "confusion_matrix"})

    config.paths.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selection.pipeline, config.paths.model_path)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": config.random_seed,
        "best_model": selection.best_trial.model,
        "best_params": selection.best_trial.params,
        "cleaning": cleaning_report.as_dict(),
        "split": {
            "test_size": config.split.test_size,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_good_share": round(float(y_train.mean()), 4),
            "test_good_share": round(float(y_test.mean()), 4),
        },
        "model_selection": {
            "scoring": config.model.scoring,
            "cv_folds": config.model.cv_folds,
            "trials": selection.results,
        },
        "test_metrics": test_metrics,
        "model_path": str(config.paths.model_path),
    }
    write_json(summary, config.paths.metrics_path)
    logger.info("Model saved to %s; metrics saved to %s", config.paths.model_path, config.paths.metrics_path)
    return summary
