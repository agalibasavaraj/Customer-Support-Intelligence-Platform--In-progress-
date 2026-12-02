from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer(
    max_features: int = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
) -> TfidfVectorizer:
    if max_features < 1:
        raise ValueError("max_features must be positive")
    if min_df < 1:
        raise ValueError("min_df must be positive")
    return TfidfVectorizer(
        dtype=np.float32,
        max_features=max_features,
        min_df=min_df,
        ngram_range=ngram_range,
        sublinear_tf=True,
    )

