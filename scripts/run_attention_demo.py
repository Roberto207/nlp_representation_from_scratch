#!/usr/bin/env python3
"""Roda self-attention (Q/K/V) do zero sobre uma frase jurídica real do
corpus e salva o heatmap dos pesos de atenção.

Uso:
    python scripts/run_attention_demo.py               # bidirecional (estilo BERT)
    python scripts/run_attention_demo.py --causal       # autoregressivo (estilo GPT)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from nlp_representation_from_scratch.attention.plotting import plot_attention_heatmap
from nlp_representation_from_scratch.attention.self_attention import (
    init_projections,
    init_random_embeddings,
    self_attention,
)
from nlp_representation_from_scratch.corpus_io import load_corpus, pick_example_sentence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_PATH = ROOT / "attention_heatmap.png"

D_MODEL = 16
D_K = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--causal", action="store_true", help="Máscara causal (estilo GPT); sem a flag, atenção bidirecional (estilo BERT)")
    parser.add_argument("--seed", type=int, default=42, help="Seed para escolher a frase de exemplo")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    corpus = load_corpus()
    doc_id, sentence = pick_example_sentence(corpus, seed=args.seed)
    tokens = re.findall(r"\w+", sentence.lower())

    print(f"Frase (de {doc_id}): {sentence}")
    print(f"Tokens ({len(tokens)}): {tokens}\n")

    X = init_random_embeddings(len(tokens), D_MODEL, seed=args.seed)
    Wq, Wk, Wv = init_projections(D_MODEL, D_K, seed=args.seed + 1)
    _, weights = self_attention(X, Wq, Wk, Wv, causal=args.causal)

    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print(f"Matriz de atenção ({'causal/GPT' if args.causal else 'bidirecional/BERT'}):")
    print(weights)
    print(f"\nSoma de cada linha (deve ser ~1.0): {weights.sum(axis=1)}")

    title = f"Self-attention {'causal (GPT)' if args.causal else 'bidirecional (BERT)'} — {doc_id}"
    plot_attention_heatmap(tokens, weights, args.out, title=title)
    print(f"\nHeatmap salvo em {args.out}")


if __name__ == "__main__":
    main()
