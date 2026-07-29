#!/usr/bin/env python3
"""Treina o embedding estático word2vec (gensim, skip-gram) sobre o corpus
jurídico próprio e salva em models/word2vec/. Não depende de rede.

Uso:
    python scripts/train_word2vec.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from nlp_representation_from_scratch.corpus_io import load_corpus
from nlp_representation_from_scratch.representations.static_embedding import (
    DEFAULT_WORD2VEC_PATH,
    GensimWord2VecBackend,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-size", type=int, default=100)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=DEFAULT_WORD2VEC_PATH)
    args = parser.parse_args()

    corpus = load_corpus()
    backend = GensimWord2VecBackend(model_path=args.out)
    backend.train(
        list(corpus.values()),
        vector_size=args.vector_size,
        window=args.window,
        min_count=args.min_count,
        epochs=args.epochs,
    )
    print(f"Word2Vec treinado sobre {len(corpus)} documentos.")
    print(f"Vocabulário: {backend.vocabulary_size()} palavras, dimensão {backend.dimension()}.")
    print(f"Salvo em {args.out}")


if __name__ == "__main__":
    main()
