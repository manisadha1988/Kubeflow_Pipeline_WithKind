"""The training pipeline DAG with hyperparameter tuning.

    generate_data -> clean_data -> engineer_features -> split_data
                                                          |
                          ParallelFor over trials:  tune_trial (one per trial)
                                                          |
                                             select_best (collects all results)
                                                          |
                                             train_final_model -> evaluate_model

Trials come from `tuning.grids` in configs/config.yaml. They are expanded when
the pipeline is compiled, so changing the grid means recompiling the package.
"""

from kfp import dsl  # no `from __future__ import annotations`: KFP reads real annotations

from health_habits.config import load_config
from health_habits.kubeflow.components import (
    CONFIG_PATH,
    clean_data,
    engineer_features,
    evaluate_model,
    generate_data,
    select_best,
    split_data,
    train_final_model,
    tune_trial,
)
from health_habits.tuning import build_trials

_CONFIG = load_config()
TRIALS: list[str] = [trial.to_json() for trial in build_trials(_CONFIG.model, _CONFIG.tuning)]


@dsl.pipeline(
    name="health-habits-training",
    description="Generate, clean, engineer, split, tune hyperparameters, train and evaluate the health habits classifier.",
)
def health_habits_pipeline(config_path: str = CONFIG_PATH, min_roc_auc: float = 0.8):
    generated = generate_data(config_path=config_path)
    cleaned = clean_data(config_path=config_path, raw_data=generated.outputs["raw_data"])
    featured = engineer_features(config_path=config_path, clean_data=cleaned.outputs["clean_data"])
    split = split_data(config_path=config_path, features_data=featured.outputs["features_data"])

    with dsl.ParallelFor(items=TRIALS, name="hyperparameter-trials") as trial:
        tuned = tune_trial(
            config_path=config_path,
            train_data=split.outputs["train_data"],
            trial=trial,
        )

    best = select_best(results=dsl.Collected(tuned.output))
    final = train_final_model(
        config_path=config_path,
        train_data=split.outputs["train_data"],
        best_trial=best.outputs["Output"],
    )
    evaluate_model(
        config_path=config_path,
        model=final.outputs["model"],
        test_data=split.outputs["test_data"],
        min_roc_auc=min_roc_auc,
    )
