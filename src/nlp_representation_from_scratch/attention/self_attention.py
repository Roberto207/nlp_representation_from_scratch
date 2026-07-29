"""Single-head self-attention (Q/K/V) implemented from scratch in plain
numpy — no torch, no transformers. Adapted from an earlier from-scratch
exploration (bloco0.ipynb), generalized to take any sentence and to plot the
resulting attention matrix instead of just printing it.

`causal=True` reproduces GPT-style autoregressive attention (each token only
attends to itself and earlier tokens); `causal=False` reproduces BERT-style
bidirectional attention. It is the exact same function either way — the only
mechanical difference between the two pretraining objectives is this mask.
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax (subtracts the row max before exponentiating)."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def init_random_embeddings(n_tokens: int, d_model: int, seed: int = 0) -> np.ndarray:
    """Stand-in token embeddings. The mechanism being demonstrated is
    attention itself, not a learned embedding space, so a fixed random
    embedding per token is enough (same approach validated in bloco0.ipynb)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_tokens, d_model))


def init_projections(d_model: int, d_k: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random Wq, Wk, Wv projection matrices, shape (d_model, d_k) each."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(d_model)
    Wq = rng.normal(scale=scale, size=(d_model, d_k))
    Wk = rng.normal(scale=scale, size=(d_model, d_k))
    Wv = rng.normal(scale=scale, size=(d_model, d_k))
    return Wq, Wk, Wv


def self_attention(
    X: np.ndarray,
    Wq: np.ndarray,
    Wk: np.ndarray,
    Wv: np.ndarray,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Q/K/V self-attention over a sequence.

    X: (seq_len, d_model) token embeddings.
    Returns (output, attention_weights): output is (seq_len, d_k), weights is
    (seq_len, seq_len) with each row summing to 1.
    """
    seq_len, d_model = X.shape
    d_k = Wq.shape[1]

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    scores = (Q @ K.T) / np.sqrt(d_k)

    if causal:
        causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(causal_mask, -np.inf, scores)

    weights = softmax(scores, axis=-1)
    output = weights @ V
    return output, weights
