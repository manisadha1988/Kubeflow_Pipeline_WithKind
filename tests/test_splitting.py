import numpy as np
import pandas as pd

from health_habits.schema import FEATURE_COLUMNS
from health_habits.splitting import encode_target, split_train_test


def _frame(n=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(0, index=range(n), columns=FEATURE_COLUMNS)
    df["health_status"] = rng.choice(["good", "bad"], n, p=[0.7, 0.3])
    return df


def test_encode_target_maps_good_to_one():
    labels = pd.Series(["good", "bad", "good"])
    assert encode_target(labels).tolist() == [1, 0, 1]


def test_split_sizes_and_feature_columns():
    X_train, X_test, y_train, y_test = split_train_test(_frame(), test_size=0.25, seed=1)
    assert len(X_test) == 50 and len(X_train) == 150
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert "health_status" not in X_train.columns


def test_split_is_stratified():
    _, _, y_train, y_test = split_train_test(_frame(400), test_size=0.2, seed=2)
    assert abs(y_train.mean() - y_test.mean()) < 0.03
