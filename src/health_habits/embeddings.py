"""Text embeddings for meal descriptions.

Each meal column is turned into dense vectors with TF-IDF followed by a
truncated SVD (latent semantic analysis). It runs fully offline, is
deterministic, and needs no model download.

The transformer is scikit-learn compatible and is fitted inside the model
pipeline, so the vocabulary and projection come from training data only.
To swap in a neural sentence encoder later, write another class with the same
fit/transform interface and point `modeling.build_preprocessor` at it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


class TextEmbedder(BaseEstimator, TransformerMixin):
    """Embed each text column into `n_components` dimensions."""

    def __init__(self, n_components: int = 8, ngram_range: tuple[int, int] = (1, 2), random_state: int = 42):
        self.n_components = n_components
        self.ngram_range = ngram_range
        self.random_state = random_state

    def fit(self, X, y=None):
        frame = _as_frame(X)
        self.columns_ = list(frame.columns)
        self.vectorizers_: dict[object, TfidfVectorizer] = {}
        self.reducers_: dict[object, TruncatedSVD] = {}

        for column in self.columns_:
            vectorizer = TfidfVectorizer(
                ngram_range=tuple(self.ngram_range),
                token_pattern=r"[a-zA-Z]+",  # splits snake_case: "oatmeal_with_fruit"
                lowercase=True,
            )
            matrix = vectorizer.fit_transform(frame[column].astype(str))
            n_terms = matrix.shape[1]
            if n_terms < 2:
                raise ValueError(f"Column '{column}' needs at least two distinct terms to embed")

            reducer = TruncatedSVD(
                n_components=min(self.n_components, n_terms - 1),
                random_state=self.random_state,
            )
            reducer.fit(matrix)
            self.vectorizers_[column] = vectorizer
            self.reducers_[column] = reducer
        return self

    def transform(self, X) -> np.ndarray:
        check_is_fitted(self, "vectorizers_")
        frame = _as_frame(X)
        blocks = [
            self.reducers_[column].transform(
                self.vectorizers_[column].transform(frame[column].astype(str))
            )
            for column in self.columns_
        ]
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "vectorizers_")
        # Use the realised width: SVD can return fewer dimensions than requested on tiny data.
        return np.array(
            [
                f"{column}_emb_{i}"
                for column in self.columns_
                for i in range(self.reducers_[column].components_.shape[0])
            ]
        )


def _as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
