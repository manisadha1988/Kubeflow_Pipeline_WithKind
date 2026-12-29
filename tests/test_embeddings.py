import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from health_habits.embeddings import TextEmbedder


def _train_frame():
    return pd.DataFrame(
        {
            "morning_food": ["oatmeal_with_fruit", "poha", "paratha_with_butter", "fried_snacks"] * 5,
            "dinner_food": ["grilled_fish", "noodles", "fried_chicken", "dal_and_salad"] * 5,
        }
    )


def test_output_shape_is_columns_times_components():
    embedder = TextEmbedder(n_components=3).fit(_train_frame())
    out = embedder.transform(_train_frame())
    assert out.shape == (20, 6)
    assert np.isfinite(out).all()


def test_unseen_food_still_transforms():
    embedder = TextEmbedder(n_components=2).fit(_train_frame())
    unseen = pd.DataFrame({"morning_food": ["completely_new_meal"], "dinner_food": ["noodles"]})
    assert embedder.transform(unseen).shape == (1, 4)


def test_component_count_is_capped_and_consistent_with_feature_names():
    tiny = pd.DataFrame({"a": ["x_y", "x_z", "y_z"]})
    embedder = TextEmbedder(n_components=50).fit(tiny)
    out = embedder.transform(tiny)
    assert out.shape[1] < 50  # never more than the vocabulary allows
    assert len(embedder.get_feature_names_out()) == out.shape[1]


def test_transform_before_fit_raises():
    with pytest.raises(NotFittedError):
        TextEmbedder().transform(_train_frame())


def test_vocabulary_comes_from_fit_data_only():
    train = pd.DataFrame({"meal": ["alpha beta", "beta gamma", "alpha gamma"]})
    embedder = TextEmbedder(n_components=2).fit(train)
    assert "delta" not in embedder.vectorizers_["meal"].vocabulary_
