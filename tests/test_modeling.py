from health_habits.cleaning import clean_raw_dataset
from health_habits.config import EmbeddingConfig, ModelConfig
from health_habits.data_generation import generate_raw_dataset
from health_habits.features import add_derived_features
from health_habits.modeling import select_best_model, train_final_model
from health_habits.schema import FEATURE_COLUMNS
from health_habits.splitting import split_train_test
from health_habits.tuning import Trial

EMB = EmbeddingConfig(n_components=2, ngram_range=(1, 1))
CV = ModelConfig(cv_folds=2, scoring="roc_auc", candidates=("logistic_regression",))


def _train_split(small_config, catalog):
    raw = generate_raw_dataset(small_config.data_generation, catalog, seed=0)
    clean, _ = clean_raw_dataset(raw, small_config.cleaning)
    featured = add_derived_features(clean, catalog)
    X_train, _, y_train, _ = split_train_test(featured, test_size=0.25, seed=0)
    return X_train, y_train


def test_trial_parameters_reach_the_estimator(small_config, catalog):
    X_train, y_train = _train_split(small_config, catalog)
    pipeline = train_final_model(X_train, y_train, Trial("logistic_regression", {"C": 0.01}), EMB, seed=0)
    assert pipeline.named_steps["model"].C == 0.01


def test_select_best_model_returns_highest_cv_trial(small_config, catalog):
    X_train, y_train = _train_split(small_config, catalog)
    trials = [Trial("logistic_regression", {"C": c}) for c in (0.1, 1.0)]
    selection = select_best_model(X_train, y_train, trials, CV, EMB, seed=0)

    assert len(selection.results) == 2
    assert selection.best_cv_mean == max(r["cv_mean"] for r in selection.results)
    assert selection.best_trial.params["C"] in (0.1, 1.0)
    assert list(X_train.columns) == FEATURE_COLUMNS
