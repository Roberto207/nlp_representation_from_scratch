#!/usr/bin/env python3
"""Treina o tokenizador BPE do zero sobre o corpus jurídico e salva o
vocabulário/regras de merge em models/bpe/.

Uso:
    python scripts/train_bpe.py --vocab-size 800
"""
from __future__ import annotations

import argparse
from pathlib import Path

from nlp_representation_from_scratch.bpe.tokenizer import BPETokenizer
from nlp_representation_from_scratch.corpus_io import load_corpus

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "models" / "bpe"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=800)
    parser.add_argument("--min-pair-frequency", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    corpus = load_corpus()
    tokenizer = BPETokenizer(
        vocab_size=args.vocab_size, min_pair_frequency=args.min_pair_frequency
    )
    tokenizer.train(list(corpus.values()))
    tokenizer.save(args.out_dir)

    print(f"Treinado sobre {len(corpus)} documentos.")
    print(f"Vocabulário final: {len(tokenizer.vocab)} tokens ({len(tokenizer.merges)} merges).")
    print(f"Salvo em {args.out_dir}")


if __name__ == "__main__":
    main()
