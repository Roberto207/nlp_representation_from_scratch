"""Generation 1: Bag of Words — raw token counts, no notion of importance or
similarity beyond exact word overlap."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from .base import TextRepresentationBackend


class BoWBackend(TextRepresentationBackend):
    name = "bow"

    def __init__(self) -> None:
        self.vectorizer = CountVectorizer()

    def fit(self, corpus: list[str]) -> None:
        self.vectorizer.fit(corpus)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype(float)
