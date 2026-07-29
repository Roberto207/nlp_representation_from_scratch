#!/usr/bin/env python3
"""Roda a MESMA consulta pelas 4 gerações de representação (BoW, TF-IDF,
embedding estático, embedding contextual) sobre o corpus jurídico e imprime
o ranking top-k de cada uma, lado a lado.

Uso:
    python scripts/run_retrieval_comparison.py --query "cláusula de rescisão" --static-backend word2vec
"""
from __future__ import annotations

import argparse

from nlp_representation_from_scratch.corpus_io import load_corpus
from nlp_representation_from_scratch.representations.compare import compare_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--static-backend", choices=["nilc", "word2vec"], default="word2vec")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    corpus = load_corpus()
    rankings = compare_query(args.query, corpus, args.static_backend, top_k=args.top_k)

    print(f"Consulta: {args.query!r}  (corpus: {len(corpus)} documentos)\n")
    for generation, docs in rankings.items():
        print(f"=== {generation} ===")
        for rank, doc in enumerate(docs, start=1):
            print(f"{rank}. [{doc.score:.3f}] {doc.doc_id} — {doc.snippet}")
        print()


if __name__ == "__main__":
    main()
