"""Generation 2: TF-IDF — reweights BoW counts by how distinctive a term is
across the corpus, so common legal boilerplate counts less than rare terms."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import TextRepresentationBackend


class TfidfBackend(TextRepresentationBackend):
    name = "tfidf"

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer()

    def fit(self, corpus: list[str]) -> None:
        self.vectorizer.fit(corpus)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()
