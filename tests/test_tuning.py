import pytest

from health_habits.config import ModelConfig, TuningConfig
from health_habits.tuning import Trial, build_trials

MODELS = ModelConfig(cv_folds=2, scoring="roc_auc", candidates=("logistic_regression", "random_forest"))


def test_grid_expands_to_every_combination():
    tuning = TuningConfig(grids={"random_forest": {"n_estimators": [100, 200], "max_depth": [None, 8]}})
    trials = build_trials(MODELS, tuning)

    rf = [t for t in trials if t.model == "random_forest"]
    assert len(rf) == 4
    assert {(t.params["n_estimators"], t.params["max_depth"]) for t in rf} == {
        (100, None), (100, 8), (200, None), (200, 8),
    }


def test_model_without_grid_runs_once_with_defaults():
    trials = build_trials(MODELS, TuningConfig(grids={}))
    assert trials == [Trial("logistic_regression"), Trial("random_forest")]


def test_grid_for_unknown_candidate_is_rejected():
    tuning = TuningConfig(grids={"gradient_boosting": {"learning_rate": [0.1]}})
    with pytest.raises(ValueError, match="not in model.candidates"):
        build_trials(MODELS, tuning)


def test_trial_json_round_trip():
    trial = Trial("random_forest", {"n_estimators": 200, "max_depth": None})
    assert Trial.from_json(trial.to_json()) == trial
