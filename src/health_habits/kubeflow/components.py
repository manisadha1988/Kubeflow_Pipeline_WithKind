"""Kubeflow components: one per pipeline stage.

Each component runs in the project container image (HEALTH_HABITS_IMAGE) and
calls the same library functions as the local CLI, so local and pipeline runs
cannot drift apart. KFP serializes each function body, so every import lives
inside the function.

Data moves between steps as KFP artifacts (CSV tables, a joblib model, JSON
reports), not as paths on a shared disk.
"""

import os

# No `from __future__ import annotations` here: KFP reads the real annotation objects.
from kfp import dsl

IMAGE = os.environ.get("HEALTH_HABITS_IMAGE", "health-habits:0.1.0")
CONFIG_PATH = os.environ.get("HEALTH_HABITS_CONFIG", "/app/configs/config.yaml")


@dsl.component(base_image=IMAGE)
def generate_data(config_path: str, raw_data: dsl.Output[dsl.Dataset]):
    """Create the synthetic raw dataset (including realistic entry errors)."""
    from health_habits.catalog import Catalog
    from health_habits.config import load_config
    from health_habits.data_generation import generate_raw_dataset

    config = load_config(config_path)
    catalog = Catalog.from_yaml(config.paths.catalog)
    raw = generate_raw_dataset(config.data_generation, catalog, config.random_seed)
    raw.to_csv(raw_data.path, index=False)
    raw_data.metadata["rows"] = int(len(raw))


@dsl.component(base_image=IMAGE)
def clean_data(
    config_path: str,
    raw_data: dsl.Input[dsl.Dataset],
    clean_data: dsl.Output[dsl.Dataset],
    cleaning_report: dsl.Output[dsl.Artifact],
):
    """Normalise, deduplicate and range-check the raw records."""
    import json

    import pandas as pd

    from health_habits.cleaning import clean_raw_dataset
    from health_habits.config import load_config

    config = load_config(config_path)
    clean, report = clean_raw_dataset(pd.read_csv(raw_data.path), config.cleaning)
    clean.to_csv(clean_data.path, index=False)
    with open(cleaning_report.path, "w", encoding="utf-8") as fh:
        json.dump(report.as_dict(), fh, indent=2)
    clean_data.metadata["rows"] = int(len(clean))


@dsl.component(base_image=IMAGE)
def engineer_features(
    config_path: str,
    clean_data: dsl.Input[dsl.Dataset],
    features_data: dsl.Output[dsl.Dataset],
):
    """Add row-wise derived features (diet score, exercise score, BMI band, ...)."""
    import pandas as pd

    from health_habits.catalog import Catalog
    from health_habits.config import load_config
    from health_habits.features import add_derived_features

    config = load_config(config_path)
    catalog = Catalog.from_yaml(config.paths.catalog)
    featured = add_derived_features(pd.read_csv(clean_data.path), catalog)
    featured.to_csv(features_data.path, index=False)


@dsl.component(base_image=IMAGE)
def split_data(
    config_path: str,
    features_data: dsl.Input[dsl.Dataset],
    train_data: dsl.Output[dsl.Dataset],
    test_data: dsl.Output[dsl.Dataset],
):
    """Stratified train/test split. Only the training file is used for fitting."""
    import pandas as pd

    from health_habits.config import load_config
    from health_habits.splitting import split_frame

    config = load_config(config_path)
    train_df, test_df = split_frame(
        pd.read_csv(features_data.path),
        test_size=config.split.test_size,
        seed=config.random_seed,
    )
    train_df.to_csv(train_data.path, index=False)
    test_df.to_csv(test_data.path, index=False)
    train_data.metadata["rows"] = int(len(train_df))
    test_data.metadata["rows"] = int(len(test_df))


@dsl.component(base_image=IMAGE)
def tune_trial(config_path: str, train_data: dsl.Input[dsl.Dataset], trial: str) -> str:
    """Cross-validate one hyperparameter trial on the training data.

    `trial` is a JSON string such as {"model": "random_forest", "params": {...}}.
    Returns the CV result as JSON. One of these runs per trial, in parallel.
    """
    import json

    import pandas as pd

    from health_habits.config import load_config
    from health_habits.modeling import score_trial
    from health_habits.schema import FEATURE_COLUMNS, TARGET
    from health_habits.splitting import encode_target
    from health_habits.tuning import Trial

    config = load_config(config_path)
    train_df = pd.read_csv(train_data.path)
    result = score_trial(
        train_df[FEATURE_COLUMNS],
        encode_target(train_df[TARGET]),
        Trial.from_json(trial),
        config.model,
        config.embedding,
        config.random_seed,
    )
    return json.dumps(result)


@dsl.component(base_image=IMAGE)
def select_best(results: list[str], report: dsl.Output[dsl.Artifact]) -> str:
    """Pick the trial with the highest CV score. Writes every trial to `report`."""
    import json

    parsed = [json.loads(item) for item in results]
    best = max(parsed, key=lambda r: r["cv_mean"])
    ranked = sorted(parsed, key=lambda r: r["cv_mean"], reverse=True)
    with open(report.path, "w", encoding="utf-8") as fh:
        json.dump({"best": best, "trials": ranked}, fh, indent=2)
    return json.dumps({"model": best["model"], "params": best["params"]})


@dsl.component(base_image=IMAGE)
def train_final_model(
    config_path: str,
    train_data: dsl.Input[dsl.Dataset],
    best_trial: str,
    model: dsl.Output[dsl.Model],
):
    """Refit the selected trial on the full training set and save it."""
    import joblib
    import pandas as pd

    from health_habits.config import load_config
    from health_habits.modeling import train_final_model as fit_trial
    from health_habits.schema import FEATURE_COLUMNS, TARGET
    from health_habits.splitting import encode_target
    from health_habits.tuning import Trial

    config = load_config(config_path)
    trial = Trial.from_json(best_trial)
    train_df = pd.read_csv(train_data.path)
    pipeline = fit_trial(
        train_df[FEATURE_COLUMNS],
        encode_target(train_df[TARGET]),
        trial,
        config.embedding,
        config.random_seed,
    )
    joblib.dump(pipeline, model.path)
    model.metadata["model"] = trial.model
    model.metadata["params"] = trial.params


@dsl.component(base_image=IMAGE)
def evaluate_model(
    config_path: str,
    model: dsl.Input[dsl.Model],
    test_data: dsl.Input[dsl.Dataset],
    metrics: dsl.Output[dsl.Metrics],
    report: dsl.Output[dsl.Artifact],
    min_roc_auc: float,
) -> float:
    """Score the held-out test set once. Fails the run if ROC AUC is below `min_roc_auc`."""
    import json

    import joblib
    import pandas as pd

    from health_habits.modeling import evaluate_model as score_model
    from health_habits.schema import FEATURE_COLUMNS, TARGET
    from health_habits.splitting import encode_target

    # Trusted input: the model artifact was written by the train_model step of this run.
    pipeline = joblib.load(model.path)
    test_df = pd.read_csv(test_data.path)
    result = score_model(pipeline, test_df[FEATURE_COLUMNS], encode_target(test_df[TARGET]))

    for name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        metrics.log_metric(name, result[name])
    with open(report.path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    if result["roc_auc"] < min_roc_auc:
        raise ValueError(f"Test ROC AUC {result['roc_auc']:.3f} is below the required {min_roc_auc:.3f}")
    return float(result["roc_auc"])
