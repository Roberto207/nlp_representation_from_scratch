"""Common interface shared by all four "generations" of text representation
compared in this project (BoW, TF-IDF, static embedding, contextual
embedding), so scripts/ and app/streamlit_app.py can swap between them
without branching on which one is active.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import numpy as np

_WORD_RE = re.compile(r"\w+", re.UNICODE)


class TextRepresentationBackend(ABC):
    """One representation method: fits on a corpus, then encodes any list of
    texts (documents or a query) into comparable vectors."""

    name: str

    @abstractmethod
    def fit(self, corpus: list[str]) -> None:
        """Adjusts the backend to the corpus (e.g. builds the TF-IDF
        vocabulary). No-op for backends that are already pre-trained."""

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Returns a (len(texts), dim) array — one row vector per text,
        directly comparable by cosine similarity."""


class StaticEmbeddingBackend(TextRepresentationBackend):
    """Word-level embedding backend. Subclasses only need to implement
    `word_vector` (one word -> vector or None if unknown) and `dimension`;
    `encode` is shared here as the mean of known word vectors per text —
    the standard way to turn word embeddings into a sentence/document vector.
    """

    def fit(self, corpus: list[str]) -> None:
        """Static embeddings are pre-trained or trained ahead of time by a
        dedicated script (see scripts/train_word2vec.py); nothing to do here
        unless a subclass overrides it (e.g. to train on-the-fly)."""

    @abstractmethod
    def word_vector(self, word: str) -> np.ndarray | None:
        """Returns the embedding for a single lowercase word, or None if the
        word is not in this backend's vocabulary."""

    @abstractmethod
    def dimension(self) -> int:
        """Size of the embedding vectors this backend produces."""

    def encode(self, texts: list[str]) -> np.ndarray:
        dim = self.dimension()
        rows = []
        for text in texts:
            words = _WORD_RE.findall(text.lower())
            known_vectors = [v for v in (self.word_vector(w) for w in words) if v is not None]
            rows.append(np.mean(known_vectors, axis=0) if known_vectors else np.zeros(dim))
        return np.vstack(rows)
