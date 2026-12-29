"""Kubeflow tests.

Compilation needs the `kfp` extra and is skipped without it. The component
chain is exercised by calling each component's original Python function
(`.python_func`) with local file-backed stand-ins for KFP artifacts, so the
logic is verified without a cluster.
"""

import json
from pathlib import Path

import pytest
import yaml

from health_habits.config import DEFAULT_CONFIG_PATH
from health_habits.tuning import Trial, build_trials

pytest.importorskip("kfp")

from health_habits.kubeflow.components import (  # noqa: E402
    clean_data,
    engineer_features,
    evaluate_model,
    generate_data,
    select_best,
    split_data,
    train_final_model,
    tune_trial,
)


class FakeArtifact:
    def __init__(self, path: Path):
        self.path = str(path)
        self.metadata: dict = {}


class FakeMetrics(FakeArtifact):
    def __init__(self, path: Path):
        super().__init__(path)
        self.logged: dict = {}

    def log_metric(self, name, value):
        self.logged[name] = value


@pytest.fixture
def pipeline_config(tmp_path) -> str:
    """Write a small config for the component chain and return its path."""
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["data_generation"]["n_records"] = 600
    raw["model"]["cv_folds"] = 2
    raw["model"]["candidates"] = ["logistic_regression"]
    raw["tuning"] = {"grids": {"logistic_regression": {"C": [0.1, 1.0]}}}
    raw["paths"]["catalog"] = str(DEFAULT_CONFIG_PATH.parent / "catalog.yaml")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def _run_chain(tmp_path, config_path, min_roc_auc):
    raw = FakeArtifact(tmp_path / "raw.csv")
    generate_data.python_func(config_path=config_path, raw_data=raw)

    clean = FakeArtifact(tmp_path / "clean.csv")
    clean_report = FakeArtifact(tmp_path / "clean_report.json")
    clean_data.python_func(config_path=config_path, raw_data=raw, clean_data=clean, cleaning_report=clean_report)

    features = FakeArtifact(tmp_path / "features.csv")
    engineer_features.python_func(config_path=config_path, clean_data=clean, features_data=features)

    train = FakeArtifact(tmp_path / "train.csv")
    test = FakeArtifact(tmp_path / "test.csv")
    split_data.python_func(config_path=config_path, features_data=features, train_data=train, test_data=test)

    # One tune_trial call per trial, exactly as the ParallelFor fan-out does.
    trials = build_trials(
        _load_model_cfg(config_path),
        _load_tuning_cfg(config_path),
    )
    results = [
        tune_trial.python_func(config_path=config_path, train_data=train, trial=t.to_json()) for t in trials
    ]

    report = FakeArtifact(tmp_path / "tuning_report.json")
    best = select_best.python_func(results=results, report=report)

    model = FakeArtifact(tmp_path / "model.joblib")
    train_final_model.python_func(config_path=config_path, train_data=train, best_trial=best, model=model)

    metrics = FakeMetrics(tmp_path / "metrics.json")
    test_report = FakeArtifact(tmp_path / "test_report.json")
    roc_auc = evaluate_model.python_func(
        config_path=config_path,
        model=model,
        test_data=test,
        metrics=metrics,
        report=test_report,
        min_roc_auc=min_roc_auc,
    )
    return best, roc_auc, metrics, report, test_report


def _load_model_cfg(config_path):
    from health_habits.config import load_config

    return load_config(config_path).model


def _load_tuning_cfg(config_path):
    from health_habits.config import load_config

    return load_config(config_path).tuning


def test_pipeline_compiles_to_package(tmp_path):
    from health_habits.kubeflow.runner import compile_pipeline

    package = compile_pipeline(tmp_path / "pipeline.yaml")
    spec = yaml.safe_load(package.read_text(encoding="utf-8"))
    components = set(spec["components"])
    assert {
        "comp-generate-data",
        "comp-clean-data",
        "comp-engineer-features",
        "comp-split-data",
        "comp-tune-trial",
        "comp-select-best",
        "comp-train-final-model",
        "comp-evaluate-model",
    } <= components


def test_component_chain_runs_end_to_end(tmp_path, pipeline_config):
    best, roc_auc, metrics, report, test_report = _run_chain(tmp_path, pipeline_config, min_roc_auc=0.5)

    assert Trial.from_json(best).model == "logistic_regression"
    assert roc_auc > 0.5
    assert set(metrics.logged) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    tuning = json.loads(Path(report.path).read_text())
    assert len(tuning["trials"]) == 2  # two values of C in the test grid
    assert tuning["trials"][0]["cv_mean"] >= tuning["trials"][-1]["cv_mean"]
    assert json.loads(Path(test_report.path).read_text())["test_rows"] > 0


def test_evaluate_step_fails_below_threshold(tmp_path, pipeline_config):
    with pytest.raises(ValueError, match="below the required"):
        _run_chain(tmp_path, pipeline_config, min_roc_auc=0.999)
