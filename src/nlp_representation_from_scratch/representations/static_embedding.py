"""Generation 3: static embeddings — one fixed vector per word, averaged
into a sentence/document vector by the base class. Two interchangeable
backends, chosen at runtime via `get_static_backend`:

- GensimWord2VecBackend: trained from scratch on the small legal corpus
  itself (self-contained, no download, but limited vector quality — see
  scripts/train_word2vec.py and the README limitations section).
- NILCStaticEmbeddingBackend: pretrained on a large general-domain PT-BR
  corpus by NILC/USP (higher quality, requires a one-time download — see
  scripts/download_nilc_embeddings.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from gensim.models import KeyedVectors, Word2Vec

from .base import StaticEmbeddingBackend

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORD2VEC_PATH = ROOT / "models" / "word2vec" / "legal_w2v.model"
DEFAULT_NILC_PATH = ROOT / "models" / "nilc" / "nilc_word2vec.txt"


class GensimWord2VecBackend(StaticEmbeddingBackend):
    """Word2Vec (skip-gram) trained on the legal corpus. `fit()` is
    inherited as a no-op — training happens explicitly via `train()`,
    called once by scripts/train_word2vec.py; every later run just loads
    the saved model from disk in `__init__`."""

    name = "static_word2vec"

    def __init__(self, model_path: Path | str = DEFAULT_WORD2VEC_PATH):
        self.model_path = Path(model_path)
        self._model: Word2Vec | None = None
        if self.model_path.exists():
            self._model = Word2Vec.load(str(self.model_path))

    def train(
        self,
        corpus: list[str],
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        epochs: int = 20,
    ) -> None:
        """Trains skip-gram word2vec on whitespace-tokenized corpus texts
        and persists the model to `self.model_path`."""
        tokenized = [text.lower().split() for text in corpus]
        self._model = Word2Vec(
            sentences=tokenized,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=1,  # skip-gram, same choice as the earlier bloco0.ipynb exploration
            epochs=epochs,
        )
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save(str(self.model_path))

    def vocabulary_size(self) -> int:
        return len(self._model.wv) if self._model is not None else 0

    def word_vector(self, word: str) -> np.ndarray | None:
        if self._model is None:
            raise RuntimeError("Word2Vec não treinado/carregado — rode scripts/train_word2vec.py primeiro")
        return self._model.wv[word] if word in self._model.wv else None

    def dimension(self) -> int:
        if self._model is None:
            raise RuntimeError("Word2Vec não treinado/carregado — rode scripts/train_word2vec.py primeiro")
        return self._model.vector_size


class NILCStaticEmbeddingBackend(StaticEmbeddingBackend):
    """Pretrained NILC PT-BR word2vec vectors, loaded read-only from a local
    word2vec-format text file (see scripts/download_nilc_embeddings.py)."""

    name = "static_nilc"

    def __init__(self, vectors_path: Path | str = DEFAULT_NILC_PATH):
        self.vectors_path = Path(vectors_path)
        if not self.vectors_path.exists():
            raise FileNotFoundError(
                f"{self.vectors_path} não encontrado — rode "
                "scripts/download_nilc_embeddings.py primeiro"
            )
        self._keyed_vectors = KeyedVectors.load_word2vec_format(str(self.vectors_path))

    def word_vector(self, word: str) -> np.ndarray | None:
        return self._keyed_vectors[word] if word in self._keyed_vectors else None

    def dimension(self) -> int:
        return self._keyed_vectors.vector_size


def get_static_backend(choice: Literal["nilc", "word2vec"]) -> StaticEmbeddingBackend:
    """Single point of runtime decision between the two static embedding
    backends. Used both by scripts/run_retrieval_comparison.py
    (--static-backend flag) and by app/streamlit_app.py (radio button), so
    neither duplicates this branching."""
    if choice == "nilc":
        return NILCStaticEmbeddingBackend()
    if choice == "word2vec":
        return GensimWord2VecBackend()
    raise ValueError(f"Backend estático desconhecido: {choice!r} (use 'nilc' ou 'word2vec')")
