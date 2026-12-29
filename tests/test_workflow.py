import json

import joblib

from health_habits.catalog import Catalog
from health_habits.cleaning import clean_raw_dataset
from health_habits.features import add_derived_features
from health_habits.schema import FEATURE_COLUMNS
from health_habits.utils import read_csv
from health_habits.workflow import generate_dataset, train


def test_end_to_end_training_writes_artifacts(small_config):
    generate_dataset(small_config)
    summary = train(small_config)

    assert small_config.paths.raw_data.exists()
    assert small_config.paths.processed_data.exists()
    assert small_config.paths.model_path.exists()
    assert small_config.paths.metrics_path.exists()

    metrics = json.loads(small_config.paths.metrics_path.read_text())
    assert metrics["best_model"] == "logistic_regression"
    assert metrics["test_metrics"]["roc_auc"] > 0.6  # the synthetic signal is learnable
    assert summary["split"]["test_rows"] > 0


def test_saved_model_predicts_on_engineered_features(small_config):
    generate_dataset(small_config)
    train(small_config)

    # Trusted input: this test loads the artifact that train() wrote a moment ago.
    model = joblib.load(small_config.paths.model_path)

    clean, _ = clean_raw_dataset(read_csv(small_config.paths.raw_data), small_config.cleaning)
    featured = add_derived_features(clean, Catalog.from_yaml(small_config.paths.catalog))
    predictions = model.predict(featured[FEATURE_COLUMNS].head(5))

    assert len(predictions) == 5
    assert set(predictions) <= {0, 1}
