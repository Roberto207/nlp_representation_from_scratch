#!/usr/bin/env python3
"""Demonstra a resolução de OOV (vocabulário aberto) do BPE treinado,
contrastando com um tokenizador de palavra inteira (vocabulário fechado).

Uso:
    python scripts/run_bpe_demo.py --word "desjudicializacao"
"""
from __future__ import annotations

import argparse
from pathlib import Path

from nlp_representation_from_scratch.bpe.tokenizer import BPETokenizer, pretokenize
from nlp_representation_from_scratch.corpus_io import load_corpus

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "bpe"


def _word_level_vocab(corpus: dict[str, str]) -> set[str]:
    vocab: set[str] = set()
    for text in corpus.values():
        vocab.update(pretokenize(text))
    return vocab


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--word", required=True, help="Palavra a tokenizar (idealmente fora do corpus de treino)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    tokenizer = BPETokenizer.load(args.model_dir)
    corpus = load_corpus()
    word_vocab = _word_level_vocab(corpus)

    word = args.word.lower()
    in_training_vocab = word in word_vocab

    print(f"Palavra: {word!r}")
    print(f"Está no vocabulário de palavras inteiras do corpus? {in_training_vocab}")
    print()

    print("--- Tokenizador de palavra inteira (vocabulário fechado) ---")
    print(f"'{word}'" if in_training_vocab else "<UNK>  (palavra nunca vista -> sem representação)")
    print()

    print("--- BPE treinado do zero (vocabulário aberto) ---")
    bpe_tokens = tokenizer.encode(word)
    print(f"{len(bpe_tokens)} subword(s): {bpe_tokens}")
    print(f"Decodificado de volta: {tokenizer.decode(bpe_tokens)!r}")
    print()

    single_unknown_char = any(symbol not in tokenizer.vocab for symbol in bpe_tokens)
    print(
        "Resolvido sem <UNK>: todo subword pertence ao vocabulário aprendido."
        if not single_unknown_char
        else "ATENÇÃO: algum símbolo não está no vocabulário (não deveria acontecer para caracteres vistos no treino)."
    )


if __name__ == "__main__":
    main()
