"""Generation 4: contextual embeddings via a pretrained sentence-transformer
— unlike the static generation, the same word can get a different vector
depending on the sentence it appears in. Adapted from the TF-IDF vs
sentence-transformers comparison already explored in bloco0.ipynb."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .base import TextRepresentationBackend

DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class ContextualEmbeddingBackend(TextRepresentationBackend):
    """Wraps a pretrained multilingual sentence-transformer. `fit()` is a
    no-op — the model is already pretrained, nothing corpus-specific to
    adjust before encoding."""

    name = "contextual"

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def fit(self, corpus: list[str]) -> None:
        pass

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts), show_progress_bar=False))
